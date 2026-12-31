# DEM for the ideaforge frames: download and prepare

`geoloc/geometry/dem_height.py` reads a DEM raster in the map's CRS (EPSG:32643 for ideaforge) made once by `scripts/prepare_dem.py`.
The reference map (Pleiades Neo, EPSG:32643) spans lat 19.115-19.153, lon 73.062-73.125; with a 2 km margin it lies inside one Copernicus
GLO-30 tile, `Copernicus_DSM_COG_10_N19_00_E073_00_DEM`.

```bash
mkdir -p data/dem
curl -L -o data/dem/Copernicus_DSM_COG_10_N19_00_E073_00_DEM.tif \
  https://copernicus-dem-30m.s3.amazonaws.com/Copernicus_DSM_COG_10_N19_00_E073_00_DEM/Copernicus_DSM_COG_10_N19_00_E073_00_DEM.tif
sha256sum data/dem/Copernicus_DSM_COG_10_N19_00_E073_00_DEM.tif        # write it into data/LICENSES.md
uv run python scripts/prepare_dem.py                                    # -> data/processed/dem/ideaforge_dem_utm.tif (next to, not inside, the map store)
```

The licence text locations and the attribution line are recorded in `data/LICENSES.md` (git-ignored with `data/`): the Copernicus DEM licence,
https://spacedata.copernicus.eu/documents/20126/0/CSCDA_ESA_Mission-specific+Annex.pdf and https://registry.opendata.aws/copernicus-dem/
(written from memory; open them before relying on them).

Measured on the 377 dev frames: the DEM under the frames is 5.1-14.7 m (median 10.1 m, no gaps), against `alt_takeoff_pt_dem` = 4 m on every
frame (`alt` equals `agl` on all 377).
