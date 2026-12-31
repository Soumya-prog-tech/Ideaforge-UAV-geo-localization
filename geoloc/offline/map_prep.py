"""O1 map preparation: source GeoTIFF(s) -> UTM, square pixels, Cloud-Optimized GeoTIFFs.

Per site, writes to <out_dir>/:
    map_rgb.tif     RGB COG, tiled + compressed, averaged overviews, internal validity mask
    map_gray.tif    grayscale COG (luminance), same grid, overviews and mask
    manifest.json   what was built from what (see `build_manifest`)

Everything is processed in windows (`window_px`), so maps larger than RAM are fine:
    1. source: the GeoTIFF, or a VRT mosaic of several tiles (site 09)
    2. warp window by window through a WarpedVRT (Lanczos) into a temporary tiled GeoTIFF;
       the warper's alpha band tells which output pixels the source covers -> mask. With
       `src_nodata` set, source pixels whose bands ALL equal it count as not covered too
       (e.g. the black wedges inside the Thermal-UAV ref.tif, which has no nodata value)
    3. grayscale temp from the RGB temp, window by window
    4. overviews (average) built into the temps, then a streaming copy to the COG driver
Only rasterio (bundled GDAL) is used, no GDAL command-line tools.
"""

import datetime as dt
import json
import math
from pathlib import Path
from xml.sax.saxutils import escape

import numpy as np
import rasterio
from rasterio import Affine
from rasterio.enums import Resampling
from rasterio.shutil import copy as rio_copy
from rasterio.vrt import WarpedVRT
from rasterio.warp import transform_bounds
from rasterio.windows import Window

from geoloc.geometry.crs import utm_epsg
from geoloc.provenance import git_version

LUMA = (0.299, 0.587, 0.114)  # Rec.601, the same weights as cv2.cvtColor RGB2GRAY
GDAL_TYPES = {"uint8": "Byte", "uint16": "UInt16", "int16": "Int16", "uint32": "UInt32",
              "int32": "Int32", "float32": "Float32", "float64": "Float64"}  # VRT dataType names


# ---- 1. source --------------------------------------------------------------------------

def build_mosaic_vrt(files: list[str | Path], vrt_path: str | Path) -> Path:
    """Write a VRT that mosaics tiles sharing one pixel grid (no resampling).

    Placement comes from each tile's own GeoTIFF transform. Tiles must have the same CRS,
    pixel size and band count, and sit at whole-pixel offsets from each other.
    """
    srcs = [rasterio.open(f) for f in files]
    try:
        ref = srcs[0]
        res = ref.res
        for s in srcs:
            if s.crs != ref.crs or s.count != ref.count or not np.allclose(s.res, res, rtol=1e-9):
                raise ValueError(f"{s.name}: CRS/bands/pixel size differ from {ref.name}")
        left = min(s.bounds.left for s in srcs)
        top = max(s.bounds.top for s in srcs)
        offs = []
        for s in srcs:
            x, y = (s.bounds.left - left) / res[0], (top - s.bounds.top) / res[1]
            if abs(x - round(x)) > 1e-3 or abs(y - round(y)) > 1e-3:
                raise ValueError(f"{s.name} is not on the same pixel grid (offset {x}, {y})")
            offs.append((round(x), round(y)))
        width = max(o[0] + s.width for o, s in zip(offs, srcs))
        height = max(o[1] + s.height for o, s in zip(offs, srcs))
        gt = f"{left!r}, {res[0]!r}, 0.0, {top!r}, 0.0, {-res[1]!r}"
        bands = []
        for b in range(1, ref.count + 1):
            color = ref.colorinterp[b - 1].name.capitalize()
            sources = "".join(
                f"""
    <SimpleSource>
      <SourceFilename relativeToVRT="0">{escape(str(Path(s.name).resolve()))}</SourceFilename>
      <SourceBand>{b}</SourceBand>
      <SrcRect xOff="0" yOff="0" xSize="{s.width}" ySize="{s.height}"/>
      <DstRect xOff="{o[0]}" yOff="{o[1]}" xSize="{s.width}" ySize="{s.height}"/>
    </SimpleSource>""" for o, s in zip(offs, srcs))
            bands.append(f"""  <VRTRasterBand dataType="{GDAL_TYPES[ref.dtypes[0]]}" band="{b}">
    <ColorInterp>{color}</ColorInterp>{sources}
  </VRTRasterBand>""")
        xml = (f'<VRTDataset rasterXSize="{width}" rasterYSize="{height}">\n'
               f"  <SRS>{escape(ref.crs.to_wkt())}</SRS>\n  <GeoTransform>{gt}</GeoTransform>\n"
               + "\n".join(bands) + "\n</VRTDataset>\n")
    finally:
        for s in srcs:
            s.close()
    vrt_path = Path(vrt_path)
    vrt_path.write_text(xml)
    return vrt_path


def source_path(files: list[str | Path], work_dir: str | Path) -> Path:
    """The single source GeoTIFF, or a mosaic VRT (written to work_dir) for several tiles."""
    if len(files) == 1:
        return Path(files[0])
    return build_mosaic_vrt(files, Path(work_dir) / "source_mosaic.vrt")


# ---- 2. target grid + warp ----------------------------------------------------------------

def target_grid(src, gsd_m: float) -> tuple[int, Affine, int, int]:
    """UTM zone (from the map centre) and a square-pixel grid covering the source.

    Pixels are target-aligned: the grid origin is a whole multiple of gsd_m in E and N, so
    grids of different maps (or rebuilt maps) line up exactly.
    Returns (epsg, transform, width, height).
    """
    b = src.bounds
    west, south, east, north = transform_bounds(src.crs, "EPSG:4326", *b)
    epsg = utm_epsg((west + east) / 2, (south + north) / 2)
    left, bottom, right, top = transform_bounds(src.crs, f"EPSG:{epsg}", *b, densify_pts=101)
    left, bottom = math.floor(left / gsd_m) * gsd_m, math.floor(bottom / gsd_m) * gsd_m
    right, top = math.ceil(right / gsd_m) * gsd_m, math.ceil(top / gsd_m) * gsd_m
    width, height = round((right - left) / gsd_m), round((top - bottom) / gsd_m)
    return epsg, Affine(gsd_m, 0.0, left, 0.0, -gsd_m, top), width, height


def windows(width: int, height: int, step: int):
    """Row-major windows of at most step x step covering a width x height grid."""
    for row in range(0, height, step):
        for col in range(0, width, step):
            yield Window(col, row, min(step, width - col), min(step, height - row))


def _tmp_profile(epsg, transform, width, height, count, block_px):
    return dict(driver="GTiff", dtype="uint8", count=count, width=width, height=height,
                crs=f"EPSG:{epsg}", transform=transform, tiled=True, blockxsize=block_px,
                blockysize=block_px, BIGTIFF="IF_SAFER", interleave="pixel",
                photometric="RGB" if count == 3 else "MINISBLACK")


def resolve_src_nodata(src, setting):
    """The nodata value O1 uses: None (setting null: the source's own nodata/mask only), the
    setting itself, or for "auto" the source's declared nodata if it has one, else 0 (pixels
    whose bands are all 0 are nodata, e.g. black filler without a declared nodata)."""
    if setting is None or setting != "auto":
        return setting
    return src.nodata if src.nodata is not None else 0


def warp_to_utm(src_path, tmp_path, epsg, transform, width, height, cfg) -> None:
    """Warp the source onto the target grid, window by window, into a tiled GeoTIFF + mask.

    The WarpedVRT's alpha band is the fraction of each output pixel covered by the source;
    pixels with alpha >= valid_alpha_min are valid. Invalid pixels are set to 0.
    cfg.src_nodata (default None: the source's own nodata/mask only): a source pixel whose bands
    all equal this value is not covered (UNIFIED_SRC_NODATA=YES: one dark band, e.g. R = 0 in a
    shadow, is still valid), and it is left out of the resampling kernels. "auto" must be
    resolved first (resolve_src_nodata; prepare_site does it).
    """
    nodata = cfg.get("src_nodata")
    extras = {"NUM_THREADS": "ALL_CPUS"}
    nodata_kw = {}
    if nodata is not None:
        nodata_kw["src_nodata"] = nodata
        extras["UNIFIED_SRC_NODATA"] = "YES"
    with rasterio.open(src_path) as src, WarpedVRT(
            src, crs=f"EPSG:{epsg}", transform=transform, width=width, height=height,
            resampling=Resampling[cfg["resampling"]], add_alpha=True,
            warp_mem_limit=cfg["warp_mem_mb"], warp_extras=extras, **nodata_kw) as vrt, \
            rasterio.open(tmp_path, "w", **_tmp_profile(epsg, transform, width, height, 3,
                                                        cfg["block_px"])) as dst:
        for win in windows(width, height, cfg["window_px"]):
            data = vrt.read(window=win)  # (4, h, w): R, G, B, alpha
            valid = data[3] >= cfg["valid_alpha_min"]
            rgb = np.where(valid, data[:3], 0)
            dst.write(rgb, window=win)
            dst.write_mask(valid.astype(np.uint8) * 255, window=win)


def write_gray(rgb_path, gray_path, cfg) -> None:
    """Grayscale (Rec.601 luminance) copy of the RGB temp, same grid and mask."""
    with rasterio.open(rgb_path) as src:
        prof = _tmp_profile(src.crs.to_epsg(), src.transform, src.width, src.height, 1,
                            cfg["block_px"])
        with rasterio.open(gray_path, "w", **prof) as dst:
            for win in windows(src.width, src.height, cfg["window_px"]):
                rgb = src.read(window=win).astype(np.float32)
                gray = LUMA[0] * rgb[0] + LUMA[1] * rgb[1] + LUMA[2] * rgb[2]
                dst.write(np.clip(np.rint(gray), 0, 255).astype(np.uint8), 1, window=win)
                dst.write_mask(src.read_masks(1, window=win), window=win)


# ---- 3. overviews + COG -------------------------------------------------------------------

def build_overviews(path, factors: list[int], resampling: str) -> None:
    """Internal overviews (and mask overviews) at the given decimation factors."""
    with rasterio.open(path, "r+") as ds:
        ds.build_overviews(factors, Resampling[resampling])
        ds.update_tags(ns="rio_overview", resampling=resampling)


def to_cog(tmp_path, cog_path, cfg) -> None:
    """Streaming copy of a tiled GeoTIFF (with its overviews and mask) to a COG."""
    opts = dict(COMPRESS=cfg["compress"].upper(), BLOCKSIZE=cfg["block_px"],
                OVERVIEWS="FORCE_USE_EXISTING", BIGTIFF="IF_SAFER", NUM_THREADS="ALL_CPUS")
    if cfg["compress"].lower() in ("deflate", "lzw", "zstd"):
        opts["PREDICTOR"] = "YES"
    rio_copy(tmp_path, cog_path, driver="COG", **opts)


# ---- 4. manifest --------------------------------------------------------------------------

def code_version() -> str:
    """Full git commit hash, with '-dirty' if tracked code differs from it (geoloc.provenance:
    untracked files and notebooks are ignored); 'unknown' outside git."""
    return git_version(short=False)


def build_manifest(site: str, sources: list, cog_rgb, cog_gray, cfg) -> dict:
    """Describe the prepared map: grid, overviews (measured from the files), bounds, provenance."""
    with rasterio.open(cog_rgb) as ds:
        b = ds.bounds
        levels = []
        for i, f in enumerate(ds.overviews(1)):
            with rasterio.open(cog_rgb, overview_level=i) as ov:
                levels.append({"index": i, "factor": f, "width": ov.width, "height": ov.height,
                               "gsd_m": [ov.transform.a, -ov.transform.e]})
        lb = transform_bounds(ds.crs, "EPSG:4326", *b, densify_pts=101)
        return {
            "site": site,
            "sources": [str(s) for s in sources],
            "files": {"rgb": Path(cog_rgb).name, "gray": Path(cog_gray).name},
            "epsg": ds.crs.to_epsg(),
            "transform": list(ds.transform)[:6],
            "width": ds.width, "height": ds.height,
            "gsd_m": ds.transform.a,
            "overviews": levels,
            "bounds_utm": {"left": b.left, "bottom": b.bottom, "right": b.right, "top": b.top},
            "bounds_latlon": {"west": lb[0], "south": lb[1], "east": lb[2], "north": lb[3]},
            "params": {**{k: cfg[k] for k in ("gsd_m", "resampling", "overview_resampling",
                                              "valid_alpha_min", "compress", "block_px")},
                       "src_nodata": cfg.get("src_nodata"),
                       **({"src_nodata_setting": cfg["src_nodata_setting"]}
                          if "src_nodata_setting" in cfg else {})},
            # cfg["record_times"] = False (the competition preprocess): no wall-clock value in any stored file, so two runs give the same bytes
            **({"created": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")} if cfg.get("record_times", True) else {}),
            "code_version": code_version(),
        }


# ---- orchestration ------------------------------------------------------------------------

def prepare_site(site: str, files: list[str | Path], out_dir: str | Path, cfg: dict,
                 log=print) -> dict:
    """Run O1 for one site. Returns the manifest (also written to out_dir/manifest.json)."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp_rgb, tmp_gray = out_dir / "tmp_rgb.tif", out_dir / "tmp_gray.tif"
    cog_rgb, cog_gray = out_dir / "map_rgb.tif", out_dir / "map_gray.tif"
    src = source_path(files, out_dir)
    try:
        with rasterio.Env(GDAL_TIFF_INTERNAL_MASK=True, GDAL_NUM_THREADS="ALL_CPUS"):
            with rasterio.open(src) as s:
                epsg, transform, width, height = target_grid(s, cfg["gsd_m"])
                if cfg.get("src_nodata") == "auto":     # record the value actually used
                    cfg = {**cfg, "src_nodata": resolve_src_nodata(s, "auto"),
                           "src_nodata_setting": "auto"}
            log(f"[{site}] EPSG:{epsg} {width}x{height} px at {cfg['gsd_m']} m")
            log(f"[{site}] warping ({cfg['resampling']}) ...")
            warp_to_utm(src, tmp_rgb, epsg, transform, width, height, cfg)
            log(f"[{site}] grayscale ...")
            write_gray(tmp_rgb, tmp_gray, cfg)
            for tmp, cog in ((tmp_rgb, cog_rgb), (tmp_gray, cog_gray)):
                log(f"[{site}] overviews + COG -> {cog.name}")
                build_overviews(tmp, cfg["overview_factors"], cfg["overview_resampling"])
                to_cog(tmp, cog, cfg)
    finally:
        for p in (tmp_rgb, tmp_gray):
            p.unlink(missing_ok=True)
    manifest = build_manifest(site, files, cog_rgb, cog_gray, cfg)
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
    return manifest
