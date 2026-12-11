# Finance YouTuber Prediction Tracker

A public leaderboard of how often finance YouTubers' market calls actually came true.

**How it works**

1. Lists each creator's uploads since `START_DATE` (YouTube Data API) and keeps videos whose titles look like market calls. Shorts are skipped.
2. Fetches the timestamped transcript.
3. Gemini extracts only falsifiable calls: an asset, a direction or price level, and a deadline. Output is forced into a fixed JSON schema.
4. Python (not the LLM) checks each call against Yahoo Finance closing prices. Deadlines that haven't passed are marked pending and don't count.
   Each creator's accuracy is shown next to what "always say it'll go up" would have scored on the same assets and dates, since markets mostly rose in 2022–2025.
5. Writes `frontend/leaderboard_data.json`. The site is a static page that reads that file.

## Structure

```
finance-predictor-leaderboard/
├── .github/workflows/pages.yml   ← deploys frontend/ to GitHub Pages on every push
├── backend/
│   ├── tracker.py                ← the pipeline
│   ├── scoring.py                ← deterministic scoring (no network)
│   ├── creators.json             ← the 11 creators tracked (@handle or channel_id)
│   ├── requirements.txt
│   ├── .env.example              ← copy to .env and add your keys
│   └── cache/extractions/        ← saved Gemini results, so reruns are cheap
└── frontend/
    ├── index.html
    └── leaderboard_data.json     ← generated, committed, served live
```

## Run it (Windows)

**Easiest:** after adding your keys to `backend/.env`, double-click `refresh.bat`. It sets up Python the first time, runs the tracker, and publishes the results.

Or by hand:

```
cd backend
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
copy .env.example .env
notepad .env
python tracker.py
```

Then push the new data to update the live site:

```
cd ..
git add frontend/leaderboard_data.json backend/cache
git commit -m "Refresh leaderboard"
git push
```

Preview locally any time: `cd frontend` then `python -m http.server 8000` and open http://localhost:8000.

## Keys

- **YouTube Data API**: Google Cloud Console → enable *YouTube Data API v3* → Credentials → API key.
- **Gemini**: https://aistudio.google.com/apikey. The script picks a working Flash model automatically if `GEMINI_MODEL` isn't available to your key, and tells you which it used.

## Why the data run happens on your own computer

YouTube blocks transcript requests from cloud servers (GitHub Actions, Render, Vercel). Running `tracker.py` from a home connection works; the site itself is just static files, so hosting is free.

## Adding a creator

Add a line to `backend/creators.json` with their `@handle` from their channel URL. You can use `"channel_id": "UC..."` instead of a handle.

## Known limits

- Extraction can miss calls or misread Hinglish. Every entry links to the exact second so anyone can check.
- Only assets in `scoring.py` (Nifty, Sensex, Bank Nifty, gold, silver, USD/INR, Bitcoin, S&P 500, Nasdaq, crude) plus individual stocks with a Yahoo ticker can be verified.
- Gold and silver are checked in USD/oz, so a rupee price target is scored on direction only.
- Free Gemini tier is rate limited; the script waits 6s between calls. 3 creators × 25 videos ≈ 8 minutes the first time, seconds after that thanks to the cache.
