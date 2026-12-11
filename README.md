# Beyond Square Footage — project website

This folder contains a ready-to-publish static research article, authored for Team IA (Kelian Nembo, Fatou Diaw, Nancy Zhang), Rutgers Graduate Regression Analysis, Fall 2026.

## Publish using GitHub Pages

1. Extract this ZIP. Use your existing `AmesHousing` repository (or create a new public repository if you prefer). Copy the **contents** of this folder into the repository root, preserving the `docs/` folder. If `docs/` already exists, inspect it before replacing any files. Do not upload `train.csv`.
2. Commit and push the new files to the default branch (`main`, or your repository's actual default branch).
3. On GitHub, open your repository → **Settings → Pages**. Under **Build and deployment**, set Source to **Deploy from a branch**, choose `main` (or the actual branch) and `/docs`, then save.
4. Once GitHub Pages shows a published deployment, open the displayed public URL and check it in a private/incognito browser. If using the existing `nancy-zhang-j/AmesHousing` repository, the expected URL is `https://nancy-zhang-j.github.io/AmesHousing/` (not verified live). Submit the working URL, not the GitHub repository URL.

No Quarto, R, Python or other build tools are required to publish the pre-rendered site. MathJax loads from a CDN to display equations, so an internet connection is needed for typeset math. The site is a custom static HTML implementation of the article-style layout, not a Quarto-generated site.

## Local preview and editing

Open `docs/index.html` in a browser. To serve the site locally from the extracted folder, run `python -m http.server 8000 --directory docs`, then open `http://localhost:8000/`.

The main source is `article.md`. To regenerate HTML after edits, install `mistune` and `beautifulsoup4` (`python -m pip install mistune beautifulsoup4`) and run `python build.py`. The stylesheet is `docs/style.css`. The build script contains the title, author line and abstract. It renders standard Markdown and the article's TeX math conventions. The HTML is also directly editable.

## Reproduce the research

`docs/code/phase1.ipynb` is a copy of the supplied notebook with original text/figure outputs retained, executable HTML output removed and the known partial-R² typo corrected. Obtain `train.csv` from the Kaggle competition and put it next to the notebook. Install dependencies from `docs/code/requirements.txt` and run the notebook in order. The four R Markdown files expect `data/train.csv` relative to their working directory and require the R packages listed in their setup chunks. Their log-price neighborhood work is preliminary and separate from the main Python results.

The article was prepared from saved notebook results and preliminary neighborhood analysis from the project; it is not a new independent execution of all models. Before submitting, the group should check author names, course information, results and AI-use disclosure, and verify that they agree with their actual contributions. Do not publish the working raw Kaggle dataset or course handouts.

Official GitHub Pages guidance: https://docs.github.com/en/pages/getting-started-with-github-pages/configuring-a-publishing-source-for-your-github-pages-site
