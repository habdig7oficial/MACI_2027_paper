# Supplementary page

Static page with the unfiltered and filtered phase of 21 scenes, their statistics and coordinates, and
every benchmark of the paper. It has no build step, framework or external request.

View it locally (it does not work from `file://`):

    python3 -m http.server -d docs 8000      # then open http://localhost:8000

`index.html`, `app.css` and `app.js` are written by hand. `data/` and `img/` are generated from the
sibling folders `../experiments` and `../lee_filter`:

    ../lee_filter/binds/python/.env/bin/python scripts/build_site.py          # 1 to 2 minutes
    ../lee_filter/binds/python/.env/bin/python scripts/build_site.py --data   # benchmarks only

Run `scripts/numbers.py` first when the benchmarks change: the script stops if the page and the
paper's `numbers.tex` would disagree. `data/<scene>_windows.bin` is the window the filter
chose at every pixel (gzipped bytes, meaning in `save_windows`) and `data/windows.json` the pixels of each
window. With the images they are about 107 MB, so commit them only when final.

## Sources

- Sentinel-1 interferograms and elevation: [COMET-LiCSAR](https://comet.nerc.ac.uk/comet-lics-portal/).
  LiCSAR contains modified Copernicus Sentinel data (2021–2026) analysed by the Centre for the
  Observation and Modelling of Earthquakes, Volcanoes and Tectonics (COMET).
- NISAR: L1 RIFG product, NASA/ISRO, distributed by the Alaska Satellite Facility. Coordinates come
  from the geolocation grid and the elevation model in the product.
- World outline: [Natural Earth](https://www.naturalearthdata.com/) 1:110m land, public domain.
