# dd_unit_scaling/__init__.py

# --- Pull in everything from upstream unit_scaling ---
from unit_scaling import *  # noqa: F401,F403
from unit_scaling import functional, optim  # noqa: F401 — submodules
from unit_scaling.functional import *  # noqa: F401,F403

# modules (world-size-aware)
from ._modules import (  # noqa: F811
    Linear,
    LinearReadout,
    PerDimScale,
    RMSNorm,
)

# functional (world-size-aware + compile-friendly)
from .functional import (  # noqa: F811
    GRAD_ACCUMULATION_STEPS,
    _get_effective_batch_multiplier,
    init_world_size_cache,
    linear,
    per_dim_scale,
    residual_add,
    residual_split,
    rms_norm,
    set_grad_accumulation_steps,
    silu_glu,
    softplus,
)

# optim (MuP + FSDP2)
from .optim import (  # noqa: F811
    AdamW,
    Dion2,
    NorMuon,
    cache_fan_values,
    get_cached_metadata,
)

# scale (compile-friendly)
from .scale import (  # noqa: F811
    scale_bwd,
    scale_fwd,
)
