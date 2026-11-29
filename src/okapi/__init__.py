"""okapi: Raspberry Pi control of an Orion XT10g GoTo Dobsonian and a Canon EOS Rebel T3i."""

from astropy.utils import iers

__version__ = "0.1.0"

# astropy refuses to convert times once its Earth-orientation (IERS) predictions are 30 days old
# and it cannot download a fresh table. The telescope is often offline, and a stale table costs
# under an arcsecond (UT1-UTC drifts by milliseconds), so keep working and let `okapi doctor`
# report the table's age instead of failing in the middle of a night.
iers.conf.auto_max_age = None
