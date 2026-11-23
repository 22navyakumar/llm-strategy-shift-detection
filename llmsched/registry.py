"""All runnable policies by name (baselines plus the bargaining scheduler)."""
from llmsched.bargaining import NashBargaining
from llmsched.policies import POLICIES as BASELINES

POLICIES = {**BASELINES, NashBargaining.name: NashBargaining}
