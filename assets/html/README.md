# Files for the HTML renderer

We render HTML pages in headless Chromium with JavaScript off and no internet access. The renderer needs three files in this folder. `bash scripts/get_html_assets.sh` downloads them.

- `tailwind-2.2.19.min.css` from https://cdn.jsdelivr.net/npm/tailwindcss@2.2.19/dist/tailwind.min.css
- `rick.jpg`, the placeholder image from the Design2Code repository
- `liberation-fonts-ttf-2.1.5/`, the Liberation fonts 2.1.5

`fonts.conf` is already here. To keep the files somewhere else, set `RAGRPO_HTML_ASSETS` to that folder.
