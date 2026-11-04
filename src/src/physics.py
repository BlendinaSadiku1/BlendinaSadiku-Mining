"""Real two-impulse Lambert transfers, using exactly the scoring convention in the reference evaluator."""
import math
from functools import lru_cache
from .constants import START_EPOCH, MU_TRAPPIST, MIN_TOF_DAYS

class LambertPhysics:
    def __init__(self, asteroids):
        try:
            import pykep as pk
        except ImportError as exc:
            raise RuntimeError("PyKEP is required for real orbital calculations. Use the provided environment setup.") from exc
        self.pk = pk
        self.start = pk.epoch_from_iso_string(START_EPOCH).mjd2000
        self.planets = {}
        for id_, a in asteroids.items():
            self.planets[id_] = pk.planet.keplerian(
                pk.epoch_from_iso_string(START_EPOCH), a.orbit,
                MU_TRAPPIST, 6.67430e-11 * a.mass, 1, 1.1,
                'Asteroid %d' % id_)

    @lru_cache(maxsize=500000)
    def ephemeris(self, asteroid_id, day):
        return self.planets[asteroid_id].eph(self.start + day)

    @lru_cache(maxsize=750000)
    def delta_v(self, origin, target, depart_day, tof_days):
        if origin == target or tof_days < MIN_TOF_DAYS:
            return math.inf
        try:
            r1,v1 = self.ephemeris(origin, depart_day)
            r2,v2 = self.ephemeris(target, depart_day + tof_days)
            lambert = self.pk.lambert_problem(r1=r1,r2=r2,tof=tof_days*self.pk.DAY2SEC,
                                              mu=MU_TRAPPIST,cw=False,max_revs=0)
            l1,l2 = lambert.get_v1()[0],lambert.get_v2()[0]
            dv1 = math.sqrt(sum((a-b)**2 for a,b in zip(v1,l1)))
            dv2 = math.sqrt(sum((a-b)**2 for a,b in zip(v2,l2)))
            value = dv1 + dv2
            return value if math.isfinite(value) else math.inf
        except (ValueError,RuntimeError,OverflowError,ZeroDivisionError):
            return math.inf
