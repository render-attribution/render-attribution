#!/usr/bin/env bash
# Download the three files the HTML renderer needs into assets/html/. Run from the repository root.
set -euo pipefail
cd assets/html
curl -sL -o tailwind-2.2.19.min.css https://cdn.jsdelivr.net/npm/tailwindcss@2.2.19/dist/tailwind.min.css
curl -sL -o rick.jpg https://raw.githubusercontent.com/NoviScl/Design2Code/main/Design2Code/prompting/rick.jpg
curl -sL https://github.com/liberationfonts/liberation-fonts/files/7261482/liberation-fonts-ttf-2.1.5.tar.gz | tar xz
ls
