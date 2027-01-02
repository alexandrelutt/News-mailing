# News-mailing

This project sends a daily news digest via email, with one article per category. Articles come from 20 Minutes and The Conversation.

## Installation

1. **Install [uv](https://docs.astral.sh/uv/)**, for example with `brew install uv`

2. **Clone the repository:**

   ```bash
   git clone https://github.com/alexandrelutt/News-mailing
   cd News-mailing
   ```

3. **Create the settings files** (git ignores both)

   - `.env`, with `GMAIL_ADDRESS`, `GMAIL_PASSWORD` (a Gmail app password) and `DEBUG_EMAIL`
   - `recipients.txt`, with one address per line

4. **Run the script** (it sends the emails immediately)

   ```bash
   uv run python main.py
   ```

uv installs Python and the dependencies on the first run.

## Debugging

```bash
uv run python main.py --debug
```

Only `DEBUG_EMAIL` receives the digest. Articles that were already sent are included, and nothing is marked as sent.

## How articles are chosen

`CATEGORIES`, at the top of `main.py`, lists the categories and the order in which the sources are tried: 20 Minutes first for the news of the day, The Conversation first for health, environment and science. The other source is used when the first one has nothing new. An article about a story that is already in the digest is skipped (`SAME_STORY_THRESHOLD`).

## Daily run

`.github/workflows/daily.yml` sends the digest every morning around 9:00 (Paris time) with GitHub Actions. GitHub sometimes skips a scheduled run, so there are three start times; `--once-a-day` makes sure that only one of them sends the digest. It needs three repository secrets: `RECIPIENTS` (one address per line), `GMAIL_ADDRESS` and `GMAIL_PASSWORD`.

To add or remove someone, edit `recipients.txt`, then update the secret:

```bash
gh secret set RECIPIENTS < recipients.txt
```

People unsubscribe by replying STOP. Before each send, the script looks for these replies in the mailbox of `GMAIL_ADDRESS` and skips the people who sent them. Keep these emails: deleting one subscribes the person again.
