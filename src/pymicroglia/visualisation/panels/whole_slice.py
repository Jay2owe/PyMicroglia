"""Draw the whole slice's light, added across cells; gaps stay open."""
from . import colour
from ._contract import Drawn
from .exchange import _hours


def _trace(ax, data, hue, label, options):
    table = data['table']
    if table.empty:
        ax.text(.5, .5, 'No cell was tracked for long enough', transform=ax.transAxes, ha='center')
    else:
        ax.plot(table.hours, table.value, color=hue, lw=2)
        ax.axhline(0, color=colour('muted'), lw=.8, zorder=0)
        ax.set_xlim(min(0, table.hours.min()), table.hours.max())
    ax.set(xlabel='Recording time (hours)', ylabel=label)
    ax.set_title(data['title'], loc='left')
    _hours(ax, options)
    return Drawn(table, ax)


def scaled(ax, data, *, style=None, **options):
    return _trace(ax, data, colour('circadian_purple'), 'Scaled light, added\n(standard deviations)', options)


def total(ax, data, *, style=None, **options):
    return _trace(ax, data, colour('grade_grey'), 'Total light above\nits baseline (counts)', options)
