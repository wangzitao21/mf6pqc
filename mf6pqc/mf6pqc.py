import logging
import warnings

import numpy as np

from mf6pqc.backends import (
    BackendFactory,
    NativeBackendFactory,
    initialize_phreeqcrm,
)
from mf6pqc.config import LEGACY_FIELDS, SimulationConfig
from mf6pqc.constants import SECONDS_PER_DAY, VM_MINERALS
from mf6pqc.coupling import (
    CouplingMethod,
    get_coupling_runner,
    run_sia,
    run_standard,
    run_strang,
    run_thermal_snia,
)
from mf6pqc.coupling.common import CouplingHooks
from mf6pqc.exceptions import ConfigurationError, CouplingError
from mf6pqc.input_processing import (
    _condition_indices,
    setup_mixed_ic,
    setup_single_ic,
)
from mf6pqc.kinetics import ImplicitOptions
from mf6pqc.output_processing import (
    environment_metadata,
    save_results,
)
from mf6pqc.permeability import (
    BasePermeabilityUpdater,
)
from mf6pqc.permeability import (
    DensityCoupledKozenyCarmanUpdater as DensityCoupledKozenyCarmanUpdater,
)
from mf6pqc.permeability import PowerLawUpdater as PowerLawUpdater
from mf6pqc.properties import extract_output_information, get_calculated_density
from mf6pqc.results import ResultHistory
from mf6pqc.runtime import CellState, ChemistryState, RunStatus, TransportState, bind_aliases
from mf6pqc.storage import StorageUpdater
from mf6pqc.types import ArrayLike, SIARateEvaluator
from mf6pqc.utils import require_integer

_logger = logging.getLogger(__name__)

VM_minerals = VM_MINERALS


class mf6pqc:
    """
    Reactive transport coupling MODFLOW 6 and PhreeqcRM.
    """

    def __init__(
        self,
        case_name: str = "temp_case",
        nxyz: int = 80,
        nthreads: int = 3,
        temperature: ArrayLike = 25.0,
        pressure: ArrayLike = 2.0,
        porosity: ArrayLike = 0.35,
        saturation: ArrayLike = 1.0,
        density: ArrayLike = 1.0,
        viscosity: ArrayLike = 1.0,
        d0: ArrayLike = 1.0e-9 * SECONDS_PER_DAY,
        print_chemistry_mask: ArrayLike = 0,
        componentH2O: bool = False,
        solution_density_volume: bool = False,
        db_path: str = None,
        pqi_path: str = None,
        modflow_dll_path: str = None,
        output_dir: str = None,
        workspace: str = None,
        if_update_porosity_K: bool = False,
        if_update_density: bool = False,
        if_update_diffc: bool = False,
        save_interval: int = 1,
        save_interval_offset: int = 0,
        save_steps: list[int] | None = None,
        reaction_steps: list[int] | None = None,
        progress_interval: int = 1000,
        fail_on_nonconvergence: bool = False,
        boundary_conductance_updates: dict | None = None,
        water_only_sink_rates: ArrayLike | None = None,
        use_phreeqc_calculated_density: bool = False,
        porosity_update_mask: ArrayLike = 1,
        sia_max_iterations: int = 2000,
        sia_rtol: float = 1.0e-4,
        sia_atol: float = 1.0e-9,
        sia_source_relaxation: float = 0.5,
        sia_density_relaxation: float = 0.5,
        sia_fail_on_nonconvergence: bool = True,
        sia_rate_evaluator: SIARateEvaluator | None = None,
        permeability_updater: BasePermeabilityUpdater | None = None,
        k33_ratio: float = 0.6,
        density_output_heading: str = "RHO",
        mineral_molar_volumes: dict[str, float] | None = None,
        backend_factory: BackendFactory | None = None,
        energy_enabled: bool = False,
        vsc_enabled: bool = False,
        flow_model_name: str = "gwf_model",
        energy_model_name: str = "gwe_model",
        npf_package_name: str = "NPF",
        vsc_package_name: str = "VSC",
        est_package_name: str = "EST",
        sync_gwe_temperature_to_phreeqc: bool = True,
        validate_initial_gwe_fields: bool = True,
        initial_gwe_field_tolerance: float = 1.0e-8,
        signed_components: tuple[str, ...] | list[str] = ("Charge",),
        *,
        result_storage: str = "memory",
        sia_kinetics: str = "auto",
        sia_density_tolerance: float = 1.0e-6,
        sia_density_max_iterations: int = 50,
        sia_native_density_depth: int | None = None,
        sia_tvd_max_iterations: int = 60,
        sia_charge_transport: str = "independent",
        sia_accelerate: bool = True,
        sia_mineral_tolerance: float = 1.0e-8,
        fail_on_porosity_clipping: bool = False,
        implicit_options: ImplicitOptions | None = None,
        update_specific_storage: bool = False,
        update_specific_yield: bool = False,
        storage_updater: StorageUpdater | None = None,
    ):
        """Initialize a coupled MODFLOW 6 and PhreeqcRM simulator."""
        parameters = {name: value for name, value in locals().items() if name != "self"}
        self._initialize(SimulationConfig.from_legacy(parameters))

    @classmethod
    def from_config(cls, config: SimulationConfig):
        """Construct a simulator from grouped, scientist-facing settings."""
        if not isinstance(config, SimulationConfig):
            raise TypeError("config must be a SimulationConfig instance")
        instance = cls.__new__(cls)
        instance._initialize(config)
        return instance

    def _initialize(self, config):
        self.config = config.validated()
        self.cells = CellState.from_config(self.config)
        self.chemistry = ChemistryState()
        self.transport = TransportState()
        self.lifecycle = RunStatus()
        self.history = ResultHistory()
        self.backend_factory = self.backend_factory or NativeBackendFactory()
        initialize_phreeqcrm(self)
        self.chemistry.input_revision = self.phreeqc_rm.definition_revision
        self.k_update_density_prev = self.density.copy()
        self.k_update_viscosity_prev = self.viscosity.copy()

    def setup(
        self,
        ic_map: dict,
        ic_map2: dict | None = None,
        fractions: ArrayLike | None = None,
    ) -> np.ndarray:
        """Initialize chemical conditions and compute initial equilibrium."""
        self._ensure_open()
        if self.is_setup:
            warnings.warn(
                "setup() has already completed; returning the cached initial concentrations",
                RuntimeWarning,
                stacklevel=2,
            )
            return self.initial_concentrations.copy()
        try:
            if ic_map2 is not None and fractions is not None:
                setup_mixed_ic(self.phreeqc_rm, self.nxyz, ic_map, ic_map2, fractions)
            elif ic_map2 is None and fractions is None:
                setup_single_ic(self.phreeqc_rm, self.nxyz, ic_map)
                if (
                    "kinetics" in ic_map
                    and self.phreeqc_rm.definition_revision == self.chemistry.input_revision + 1
                ):
                    self.chemistry.kinetics_ids = _condition_indices(
                        self.nxyz, "kinetics", ic_map["kinetics"]
                    )
                    self.chemistry.input_revision = self.phreeqc_rm.definition_revision
            else:
                raise ConfigurationError(
                    "ic_map2 and fractions must be provided together for mixed mode"
                )
            _logger.info("--- Running initial chemical equilibrium calculation ---")
            self.phreeqc_rm.SetTime(0.0 * SECONDS_PER_DAY)
            self.phreeqc_rm.SetTimeStep(0.0 * SECONDS_PER_DAY)
            self.phreeqc_rm.RunCells()
            initial = np.asarray(self.phreeqc_rm.GetConcentrations(), dtype=float).ravel()
            expected = self.nxyz * self.ncomps
            if initial.size != expected or not np.all(np.isfinite(initial)):
                raise CouplingError(
                    "Invalid initial concentration vector from PhreeqcRM: "
                    f"size={initial.size}, expected={expected}"
                )
            self.headings = list(self.phreeqc_rm.GetSelectedOutputHeadings())
            if self.kinetics_ids is not None and set(ic_map) <= {"solution", "kinetics"}:
                from mf6pqc.coupling.mineral_input import ensure_mineral_columns

                self.headings = ensure_mineral_columns(self, self.headings)
            if not self.headings:
                raise CouplingError(
                    "PhreeqcRM selected output has no headings; define SELECTED_OUTPUT/USER_PUNCH"
                )
            raw_selected = np.asarray(self.phreeqc_rm.GetSelectedOutput(), dtype=float)
            if raw_selected.size != len(self.headings) * self.nxyz:
                raise CouplingError(
                    "Selected output size does not match headings and nxyz: "
                    f"{raw_selected.size} != {len(self.headings)} * {self.nxyz}"
                )
            self.selected_output = raw_selected.reshape(-1, self.nxyz)
            if not np.all(np.isfinite(self.selected_output)):
                raise CouplingError("Initial selected output contains non-finite values")
            if self.if_update_density:
                if not self.use_phreeqc_calculated_density:
                    matches = [
                        index
                        for index, heading in enumerate(self.headings)
                        if heading.casefold() == self.density_output_heading.casefold()
                    ]
                    if len(matches) != 1:
                        raise ConfigurationError(
                            f"Density feedback requires exactly one {self.density_output_heading!r} selected-output heading"
                        )
                    self.chemistry.density_row = matches[0]
                get_calculated_density(self)
            if self.if_update_porosity_K:
                self.output_indices, self.mineral_volumes, self.d_mineral_names = (
                    extract_output_information(self.headings, self.mineral_molar_volumes)
                )
                if self.output_indices.size == 0:
                    raise ConfigurationError(
                        "Porosity feedback is enabled, but selected output contains no "
                        "d_<mineral> headings"
                    )
            self.initial_condition_modules = tuple(
                sorted(
                    {
                        name
                        for mapping in (ic_map, ic_map2 or {})
                        for name, value in mapping.items()
                        if np.any(np.asarray(value) >= 0)
                    }
                )
            )
            self.initial_concentrations = initial.copy()
            self.results.append(self.selected_output.copy())
            self.result_times.append(0.0)
            self.is_setup = True
            return initial
        except BaseException:
            self.finalize()
            raise

    def run(
        self, method: CouplingMethod | str | None = None, *, hooks: CouplingHooks | None = None
    ) -> None:
        """Advance a configured SNIA, SIA, Strang, or ThermalSNIA simulation."""
        if method is None:
            self._run_coupling(run_standard, CouplingMethod.SNIA, hooks=hooks)
            return
        normalized, runner = get_coupling_runner(method)
        self._run_coupling(runner, normalized, hooks=hooks)

    def run_SNIA(self, *, hooks: CouplingHooks | None = None) -> None:
        """Run the sequential non-iterative coupling loop explicitly."""
        self._run_coupling(run_standard, CouplingMethod.SNIA, hooks=hooks)

    def run_SIA(self, *, hooks: CouplingHooks | None = None) -> None:
        """Run the SIA coupling loop with source feedback."""
        self._run_coupling(run_sia, CouplingMethod.SIA, hooks=hooks)

    def run_Strang(self, *, hooks: CouplingHooks | None = None) -> None:
        """Run symmetric transport-reaction-transport Strang splitting."""
        self._run_coupling(run_strang, CouplingMethod.STRANG, hooks=hooks)

    def run_ThermalSNIA(self, *, hooks: CouplingHooks | None = None) -> None:
        """Run explicit GWF-GWT-GWE-VSC reactive transport."""
        self._run_coupling(run_thermal_snia, CouplingMethod.THERMAL_SNIA, hooks=hooks)

    def _run_coupling(
        self,
        runner,
        method: CouplingMethod | str | None = None,
        *,
        hooks: CouplingHooks | None = None,
    ) -> None:
        """Apply lifecycle guards around a coupling algorithm."""
        self._ensure_open()
        if self._run_active:
            raise CouplingError("A coupling run is already active")
        if self._run_completed:
            raise CouplingError(
                "This simulator has already completed a run; create a new instance "
                "for another simulation"
            )
        if self.reaction_steps is not None and method is not CouplingMethod.SNIA:
            raise ConfigurationError(
                "reaction_steps is currently implemented only for SNIA; "
                f"received coupling method {method!r}"
            )
        is_thermal = method is CouplingMethod.THERMAL_SNIA
        if self.energy_enabled and not is_thermal:
            raise ConfigurationError(
                "energy_enabled=True requires method='ThermalSNIA'; legacy "
                "SNIA/SIA/Strang paths intentionally remain unchanged"
            )
        if is_thermal and not self.energy_enabled:
            raise ConfigurationError("ThermalSNIA requires energy_enabled=True")
        if hooks is not None:
            if not isinstance(hooks, CouplingHooks):
                raise ConfigurationError("hooks must be a CouplingHooks instance")
            if method is not CouplingMethod.SNIA and (
                hooks.on_transport is not None or hooks.on_reaction is not None
            ):
                raise ConfigurationError("Transport and reaction hooks require SNIA")
        self._coupling_hooks = hooks
        self._run_active = True
        if isinstance(method, CouplingMethod):
            self.last_coupling_method = method.value
        elif method is not None:
            self.last_coupling_method = str(method)
        else:
            self.last_coupling_method = runner.__name__
        try:
            runner(self)
        except BaseException:
            self.finalize()
            raise
        else:
            self._run_completed = True
        finally:
            self._run_active = False
            self._coupling_hooks = None

    def coupling_diagnostics(self):
        """Return compact run statistics, including the actual chemistry path."""
        if self.last_coupling_method != "SIA":
            return self.implicit_diagnostics.copy()
        variants = {d["variant"] for d in self.sia_diagnostics if "variant" in d}
        summary = dict(
            variant=next(iter(variants)) if len(variants) == 1 else "mixed",
            chemistry_calls=sum(d.get("chemistry_calls", 0) for d in self.sia_diagnostics),
            kinetic_integrations=sum(
                d.get("kinetic_integrations", 0) for d in self.sia_diagnostics
            ),
            mean_iterations=float(np.mean(self.sia_iterations)) if self.sia_iterations else 0.0,
            max_iterations=max(self.sia_iterations, default=0),
        )
        outer = [d for d in self.sia_diagnostics if "density_iterations" in d]
        if outer:
            summary.update(
                density_iterations=sum(d["density_iterations"] for d in outer),
                max_density_iterations=max(d["density_iterations"] for d in outer),
                max_density_residual=max(d["density_residual"] for d in outer),
            )
        tvd = [d for d in self.sia_diagnostics if "tvd_native_checks" in d]
        if tvd:
            summary.update(
                tvd_native_checks=sum(d["tvd_native_checks"] for d in tvd),
                tvd_predictions=sum(d["tvd_predictions"] for d in tvd),
                tvd_iterations=sum(d["tvd_iterations"] for d in tvd),
                substeps=sum(d["substeps"] for d in tvd),
                retries=sum(d["retries"] for d in tvd),
                max_substeps=max(d["substeps"] for d in tvd),
                min_dt_days=min(d["min_dt_days"] for d in tvd),
                max_substep_iterations=max(d["max_substep_iterations"] for d in tvd),
                max_gwt_defect=max(d["max_gwt_defect"] for d in tvd),
                max_kinetic_residual=max(d["max_kinetic_residual"] for d in tvd),
                rejected_chemistry_calls=sum(d["rejected_chemistry_calls"] for d in tvd),
                attempted_sweeps=sum(d["attempted_sweeps"] for d in tvd),
            )
        variable = [d for d in self.sia_diagnostics if "dry_cells" in d]
        if variable:
            summary.update(
                min_saturation=min(d["min_saturation"] for d in variable),
                max_dry_cells=max(d.get("max_dry_cells", d["dry_cells"]) for d in variable),
                rewetted_cells=sum(d["rewetted_cells"] for d in variable),
            )
        operators = [d["transport_groups"] for d in self.sia_diagnostics if "transport_groups" in d]
        if operators:
            summary.update(
                max_transport_groups=max(operators),
                charge_transport=self.config.sia.charge_transport,
            )
        return summary

    def save_results(self, filename: str = None) -> None:
        """Save selected outputs and transport properties to disk."""
        from mf6pqc.energy import energy_result_payload

        save_results(
            self.output_dir,
            self.case_name,
            self.headings,
            self.results,
            self.results_porosity,
            self.results_K,
            self.results_diffc,
            self.if_update_porosity_K,
            self.if_update_diffc,
            filename,
            result_times=self.result_times,
            metadata={
                "completed": self._run_completed,
                "nxyz": self.nxyz,
                "nthreads": self.nthreads,
                "chemistry_backend": type(self.backend_factory).__name__,
                "chemistry_processes": min(
                    self.nxyz, getattr(self.backend_factory, "processes", 1)
                ),
                "components": self.components,
                "environment": environment_metadata(),
                "inputs": self.input_provenance,
                "coupling_method": self.last_coupling_method,
                "logical_steps": self.final_time_step_index,
                "wall_time_seconds": self.last_run_wall_time_seconds,
                "modflow_convergence_failures": self.modflow_convergence_failures,
                "sia_iterations": self.sia_iterations,
                "sia_convergence_failures": self.sia_convergence_failures,
                "sia_diagnostics": self.sia_diagnostics,
                "implicit_diagnostics": self.implicit_diagnostics,
                "porosity_clipping": self.porosity_clipping,
                "converged": self._run_completed
                and not (self.modflow_convergence_failures or self.sia_convergence_failures),
                "result_storage": self.result_storage,
            },
            energy_results=energy_result_payload(self),
            storage_results=dict(self.history.storage_fields()),
        )

    def finalize(self) -> None:
        """Finalize simulation and release resources."""
        if self._modflow_finalized and self._chemistry_finalized:
            return
        _logger.info("--- Finalizing simulation, releasing resources ---")
        if self.modflow_api is None:
            self._modflow_finalized = True
        elif not self._modflow_finalized:
            try:
                self.modflow_api.finalize()
                _logger.info("MODFLOW API closed")
            except Exception as exc:
                warnings.warn(
                    f"MODFLOW API finalization failed: {exc}",
                    ResourceWarning,
                    stacklevel=2,
                )
            finally:
                self._modflow_finalized = True
        if self.phreeqc_rm is None:
            self._chemistry_finalized = True
        elif not self._chemistry_finalized:
            for operation in ("CloseFiles", "MpiWorkerBreak"):
                try:
                    getattr(self.phreeqc_rm, operation)()
                except Exception as exc:
                    warnings.warn(
                        f"PhreeqcRM {operation} failed: {exc}",
                        ResourceWarning,
                        stacklevel=2,
                    )
            self._chemistry_finalized = True
        self.phreeqc_rm = None
        self.modflow_api = None
        self.storage_feedback = None
        self.sim = None
        self.is_setup = False

    def _ensure_open(self) -> None:
        """Reject reuse of closed native solver state."""
        if getattr(self, "_chemistry_finalized", False) or getattr(
            self, "_modflow_finalized", False
        ):
            raise CouplingError("This simulator is finalized; create a new instance")

    def __enter__(self):
        """Return this simulator for use as a context manager."""
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> bool:
        """Release native resources when leaving a context block."""
        self.finalize()
        return False

    def get_components(self) -> list:
        """Retrieve reactive component names."""
        return list(self.components)

    def get_initial_concentrations(self, number: float) -> np.ndarray:
        """Retrieve boundary concentration for a single value."""
        self._ensure_open()
        number = require_integer("solution number", number, minimum=0)
        bc1 = np.full(1, number, dtype=np.int32)
        return self.phreeqc_rm.InitialPhreeqc2Concentrations(bc1)


# PEP 8 public name for new code; the historical lowercase class remains the
# implementation so existing imports, notebooks, and serialized metadata keep
# working unchanged.
MF6PQC = mf6pqc

bind_aliases(
    mf6pqc,
    {
        **{name: f"config.{path}" for name, path in LEGACY_FIELDS.items()},
        **{name: f"cells.{name}" for name in CellState.__dataclass_fields__},
        **{
            name: f"chemistry.{name}"
            for name in ChemistryState.__dataclass_fields__
            if name != "backend"
        },
        **{
            name: f"transport.{name}"
            for name in TransportState.__dataclass_fields__
            if name not in {"backend", "simulation"}
        },
        **{name: f"lifecycle.{name}" for name in RunStatus.__dataclass_fields__},
        **{name: f"history.{name}" for name in ResultHistory.__dataclass_fields__},
        "phreeqc_rm": "chemistry.backend",
        "modflow_api": "transport.backend",
        "sim": "transport.simulation",
        "perm_updater": "config.feedback.permeability_updater",
        "_run_active": "lifecycle.active",
        "_run_completed": "lifecycle.completed",
        "_chemistry_finalized": "lifecycle.chemistry_finalized",
        "_modflow_finalized": "lifecycle.modflow_finalized",
        "_coupling_hooks": "lifecycle.hooks",
    },
)
