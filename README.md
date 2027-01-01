# News-mailing

This project aims to create a system that sends daily news digests via email. Articles come from 20 Minutes (world news) and The Conversation (international section).

## Installation

To get started, follow these steps:

1. **Clone the repository:**

   ```bash
   git clone https://github.com/alexandrelutt/News-mailing
   cd News-mailing
   ```

2. **Create a virtual environment (recommended):**

   ```bash
   python -m venv venv
   source venv/bin/activate
   ```

3. **Install dependencies** (then list your recipients in `recipients.txt`, one address per line, and put `GMAIL_ADDRESS` and `GMAIL_PASSWORD` in a `.env` file)

   ```bash
   bash setup.sh
   ```

4. **Run the script** (it sends the emails immediately)

   ```bash
   python3 main.py
   ```

## Daily run

`.github/workflows/daily.yml` sends the digest every day at 7:17 (Paris time) with GitHub Actions. It needs three repository secrets: `RECIPIENTS` (one address per line), `GMAIL_ADDRESS` and `GMAIL_PASSWORD`.
