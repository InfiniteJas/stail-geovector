"""GeoVector: prospectivity mapping and survey planning from digitized geological maps.

The package converts semantic vector layers extracted from archival geological
maps into (1) a mineral prospectivity heatmap and (2) executable field and
flight plans. Developed by Shekaradan Tys AI Lab (STAIL).

Modules:
    dxf_repair: Repairs DXF files produced by LibreDWG.
    masks: Renders semantic raster masks from DXF layers.
    prospectivity: Trains and validates a prospectivity model on mask features.
    routing: Builds cost surfaces, least-cost paths and orienteering routes.
    flight_export: Exports routes to autopilot and GPS formats.
    demo_map: Renders an interactive web map of results.
"""

__version__ = "0.1.0"
__all__ = [
    "dxf_repair",
    "masks",
    "prospectivity",
    "routing",
    "flight_export",
    "demo_map",
]
