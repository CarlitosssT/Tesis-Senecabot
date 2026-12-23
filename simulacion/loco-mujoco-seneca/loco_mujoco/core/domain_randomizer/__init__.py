from .base import DomainRandomizer
from .no_randomization import NoDomainRandomization
from .default import DefaultRandomizer
from .slope import SlopeRandomizer    # [SENECA LOCAL CHANGE] slope walking via tilted gravity
from .sensor_noise import SensorNoiseRandomizer    # [SENECA LOCAL CHANGE 2026-12-22] measurement noise

# register all domain randomizers
NoDomainRandomization.register()
DefaultRandomizer.register()
SlopeRandomizer.register()
SensorNoiseRandomizer.register()
