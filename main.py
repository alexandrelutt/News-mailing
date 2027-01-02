import argparse
import email
import email.policy
import html
import imaplib
import os
import re
import math
import nltk
import numpy as np
import smtplib
import requests
import time
import datetime
import xml.etree.ElementTree as ET
from dotenv import load_dotenv
import logging

logger = logging.getLogger(__name__)

from bs4 import BeautifulSoup
from datetime import date
from zoneinfo import ZoneInfo
from urllib.parse import urljoin
from urllib.request import Request, urlopen
from email.message import EmailMessage
from email.utils import formataddr, parseaddr
from sklearn.feature_extraction.text import TfidfVectorizer
from nltk.corpus import stopwords
from nltk.stem.snowball import SnowballStemmer

SENT_LINKS_FILE = 'sent_links.txt'

TWENTY = '20 Minutes'
TWENTY_URL = 'https://www.20minutes.fr/'
CONVERSATION = 'The Conversation'

# One article per category. The sources are tried in this order: 20 Minutes first for the news
# of the day, The Conversation first for the topics where its researchers bring more.
CATEGORIES = [
    {'name': 'Monde', 'sources': [TWENTY, CONVERSATION],
     TWENTY: ['monde'], CONVERSATION: 'international'},
    {'name': 'Politique et société', 'sources': [TWENTY, CONVERSATION],
     TWENTY: ['politique', 'societe'], CONVERSATION: 'politique'},
    {'name': 'Économie', 'sources': [TWENTY, CONVERSATION],
     TWENTY: ['economie'], CONVERSATION: 'economie'},
    {'name': 'Santé', 'sources': [CONVERSATION, TWENTY],
     TWENTY: ['sante'], CONVERSATION: 'sante'},
    {'name': 'Environnement', 'sources': [CONVERSATION, TWENTY],
     TWENTY: ['planete'], CONVERSATION: 'environnement'},
    {'name': 'Sciences', 'sources': [CONVERSATION, TWENTY],
     TWENTY: ['sciences'], CONVERSATION: 'technologie'},
]
NBR_DAYS = 3
NBR_CANDIDATES = 5 # articles tried per source and category
# Two articles above this similarity (0 to 1) are about the same story.
# Measured on real articles: 0.31 to 0.50 for the same story, 0.23 at most otherwise.
SAME_STORY_THRESHOLD = 0.28

# True as long as sentences are copied from the articles and chosen by word statistics
AI_TAG = "[Aucune IA n'a été utilisée pour générer ces résumés]"
DIGEST_NOTE = ('Extraits des articles originaux : certaines phrases sont omises. Les passages entre « » sont des propos '
               "ou des titres cités par l'article.")
# Cookie notices and links to other articles found among the paragraphs
BOILERPLATE = re.compile(r'(dépôt de|tous les|gestion des) cookies|choix de consentement|^(à|a) lire aussi|^publié le',
                         re.IGNORECASE)
# "l'OTAN" -> "OTAN", "qu'il" -> "il"
ELISION = re.compile(r"\b(?:[cdjlmnst]|qu|jusqu|lorsqu|puisqu|quoiqu)'", re.IGNORECASE)
STEMMER = SnowballStemmer('french')
months = ['janvier', 'février',
          'mars', 'avril',
          'mai', 'juin',
          'juillet', 'août',
          'septembre', 'octobre',
          'novembre', 'décembre'
         ]

extraction_percentage = 0.6
conversation_percentage = 0.15 # share of sentences kept (these articles are long)

UNSUBSCRIBE_NOTE = 'Si vous ne souhaitez plus recevoir ce type de mail, répondez simplement STOP.'
SENDER_NAME = "L'actu d'Alexandre"
ATOM = '{http://www.w3.org/2005/Atom}'

def get_words(text):
    """Stems of the meaningful French words of a text."""
    text = ELISION.sub('', text.lower().replace('’', "'"))
    words = re.findall(r'[^\W_]+', text)
    ignored = set(stopwords.words('french'))
    return [STEMMER.stem(word) for word in words if word not in ignored]

def get_similarity(article_1, article_2):
    """Similarity of two articles, based on their titles and first 300 words."""
    texts = [a['title'] + ' ' + ' '.join(a['text'].split()[:300]) for a in (article_1, article_2)]
    X = TfidfVectorizer(tokenizer=get_words, token_pattern=None, use_idf=False, sublinear_tf=True).fit_transform(texts)
    return (X[0] @ X[1].T).sum()

def get_sentence_weights(X):
    """How close each sentence is to the whole article (cosine similarity)."""
    centroid = np.asarray(X.mean(axis=0)).ravel()
    return (X @ centroid) / np.linalg.norm(centroid)

def get_sentence_treshold(weights, treshold):
    sorted_weights = sorted(weights, reverse=True)
    proportion = treshold*len(weights)
    first_ok_idx = max(math.ceil(proportion) - 1, 0)
    optimal_weight = sorted_weights[first_ok_idx]
    return optimal_weight

def get_sentence_spans(text):
    """Sentence offsets, one paragraph at a time, with closing quotes kept in their sentence."""
    tokenizer = nltk.tokenize.PunktTokenizer('french')
    spans = []
    for paragraph in re.finditer(r'[^\n]+', text):
        first = len(spans)
        for start, end in tokenizer.span_tokenize(paragraph.group()):
            start, end = start + paragraph.start(), end + paragraph.start()
            closing = re.match(r'\s*[»”]\s*', text[start:end])
            if closing and len(spans) > first:
                spans[-1] = (spans[-1][0], start + len(closing.group().rstrip()))
                start += closing.end()
            if start < end:
                spans.append((start, end))
    return spans

def get_quotes(text):
    """Offsets (start, end) of each quotation, quotation marks included."""
    quotes = []
    pairs = {'«': '»', '“': '”', '"': '"'}
    for paragraph in re.finditer(r'[^\n]+', text):
        closer, depth, start = None, 0, 0
        for i in range(paragraph.start(), paragraph.end()):
            char = text[i]
            if closer is None:
                if char in pairs:
                    closer, depth, start = pairs[char], 1, i
            elif char == closer:
                depth -= 1
                if depth == 0:
                    quotes.append((start, i + 1))
                    closer = None
            elif pairs.get(char) == closer:
                depth += 1
        if closer is not None: # never closed: assume it stops with the paragraph
            quotes.append((start, paragraph.end()))
    return quotes

def normalize_quotes(text):
    """Write every quotation with French quotation marks."""
    for start, end in reversed(get_quotes(text)):
        quoted = text[start:end]
        if quoted[0] in '"“' and quoted[-1] in '"”':
            text = text[:start] + '« ' + quoted[1:-1].strip() + ' »' + text[end:]
    return text

def has_speaker(text, span, quote):
    """True if the sentence has words outside the quotation, usually saying who is speaking."""
    before = text[span[0]:max(span[0], quote[0])]
    after = text[min(span[1], quote[1]):span[1]]
    return len(re.findall(r'\w+', before + ' ' + after)) >= 2

def get_sentence_infos(text, percentage):
    sentence_list = [text[start:end] for start, end in get_sentence_spans(text)]
    X = TfidfVectorizer(tokenizer=get_words, token_pattern=None).fit_transform(sentence_list)
    sentences_tfid_weights = list(get_sentence_weights(X))
    sentence_treshold = get_sentence_treshold(sentences_tfid_weights, percentage)
    return sentence_list, X, sentences_tfid_weights, sentence_treshold

def is_article_paragraph(paragraph):
    """Menus, captions and author lines are short or do not end like a sentence."""
    return (len(paragraph.split()) >= 4
            and re.search(r'[.!?…:»”")]$', paragraph) is not None
            and BOILERPLATE.search(paragraph) is None)

def get_article_text(soup):
    for tag in soup.select('nav, footer, aside, form, figure, script, style, .twitter-tweet'):
        tag.decompose()
    container = soup.find('article')
    if container is None or not container.find('p'):
        container = soup
    paragraphs = [' '.join(p.get_text().split()) for p in container.find_all('p')]
    return '\n'.join(p for p in paragraphs if is_article_paragraph(p))

def get_article(link):
    req = Request(link, headers={'User-Agent': 'XYZ/3.0'})
    webpage = urlopen(req, timeout=10).read()
    soup = BeautifulSoup(webpage, 'html.parser')

    title = ' '.join(soup.find_all("title")[0].get_text().split())
    return title, get_article_text(soup)

def save_text(directory, title, suffix, text):
    filename = re.sub(r'[^\w-]+', '_', title).strip('_')[:80]
    with open(f'{directory}/{filename}{suffix}.txt', 'w', encoding='utf-8') as f:
        f.write(text)

def get_summary(text, percentage=None):
    if percentage is None:
        percentage = extraction_percentage
    text = normalize_quotes(text)
    sentence_list, X, sentences_tfid_weights, sentence_treshold = get_sentence_infos(text, percentage)
    spans = get_sentence_spans(text)
    picked = {i for i in range(X.shape[0]) if sentences_tfid_weights[i] >= sentence_treshold}

    # quote_of[i]: the quotation that sentence i shares with other sentences
    quote_of = {}
    unknown_speaker = set()
    for quote in get_quotes(text):
        group = [i for i, (start, end) in enumerate(spans) if start < quote[1] and end > quote[0]]
        speakers = [i for i in group if has_speaker(text, spans[i], quote)]
        if len(group) > 1:
            for i in group:
                quote_of.setdefault(i, []).append(quote)
            if picked.intersection(group) and speakers and not picked.intersection(speakers):
                picked.add(speakers[-1]) # keep the sentence that says who is speaking
        if not speakers:
            unknown_speaker.add(quote)

    summary = ''
    ordered = sorted(picked)
    for position, i in enumerate(ordered):
        start, end = spans[i]
        previous = ordered[position - 1] if position > 0 else None
        following = ordered[position + 1] if position + 1 < len(ordered) else None
        sentence = sentence_list[i]
        cut_in_quote = False
        for quote in quote_of.get(i, []):
            continues = quote in quote_of.get(previous, [])
            if quote[0] < start and not continues:
                sentence = '« ' + sentence
            if quote[1] > end and quote not in quote_of.get(following, []):
                sentence += ' »'
            if continues and previous != i - 1:
                cut_in_quote = True
        if any(quote[0] < end and quote[1] > start
               and (quote[1] <= end or quote not in quote_of.get(following, []))
               for quote in unknown_speaker):
            sentence += ' [auteur de la citation non précisé]'

        # Same paragraphs as the article. Cuts are only shown inside a quotation.
        if previous is None:
            summary += '       '
        elif '\n' in text[spans[previous][1]:start]:
            summary += '\n       '
        else:
            summary += ' [...] ' if cut_in_quote else ' '
        summary += sentence
    return summary

def get_sent_marker():
    """Line of SENT_LINKS_FILE that says the digest of the day was sent."""
    return f'# sent on {datetime.datetime.now(ZoneInfo("Europe/Paris")).date()}'

def get_sent_lines():
    if not os.path.exists(SENT_LINKS_FILE):
        return []
    with open(SENT_LINKS_FILE, encoding='utf-8') as f:
        return [line.strip() for line in f if line.strip()]

def get_sent_links():
    return [line for line in get_sent_lines() if not line.startswith('#')]

def save_sent_links(links):
    with open(SENT_LINKS_FILE, 'w', encoding='utf-8') as f:
        f.write('\n'.join(links[-500:] + [get_sent_marker()]) + '\n')

def get_20minutes_links(page_url):
    """Links of the recent articles of a page, with their section."""
    page = requests.get(page_url, timeout=10)
    page.raise_for_status()
    soup = BeautifulSoup(page.text, 'html.parser')
    oldest = date.today() - datetime.timedelta(days=NBR_DAYS)

    found_dated_link = False
    links = {}
    for a in soup.find_all('a', href=True):
        link = urljoin(page_url, a['href']).split('#')[0].split('?')[0]
        match = re.search(r'20minutes\.fr/([\w-]+)/(?:.*/)?\d+-(20\d{6})-', link)
        if not match:
            continue
        try:
            published = datetime.datetime.strptime(match.group(2), '%Y%m%d').date()
        except ValueError:
            continue
        found_dated_link = True
        if published >= oldest and not re.search(r'-direct(-|$)', link):
            links[link] = match.group(1)

    if not found_dated_link:
        raise RuntimeError('No dated article link found: the site may have changed or blocked the request')
    return links

class TwentyMinutes:
    def __init__(self):
        self.front_page = None

    def get_candidates(self, sections):
        if self.front_page is None:
            self.front_page = get_20minutes_links(TWENTY_URL + 'actu-generale')
        links = [link for link, section in self.front_page.items() if section in sections]
        # The front page may not have enough articles of this category
        for section in sections:
            if len(links) >= NBR_CANDIDATES:
                break
            try:
                found = get_20minutes_links(f'{TWENTY_URL}{section}/')
                links += [link for link, name in found.items() if name == section and link not in links]
            except Exception as error:
                logger.warning(f'{TWENTY}: no list of articles for {section} ({type(error).__name__})')
        return [{'link': link} for link in links]

    def load(self, candidate):
        title, text = get_article(candidate['link'])
        return {**candidate, 'title': title, 'text': text, 'authors': '',
                'source': TWENTY, 'percentage': extraction_percentage}

class Conversation:
    def get_candidates(self, section):
        page = requests.get(f'https://theconversation.com/fr/{section}/articles.atom', timeout=20)
        page.raise_for_status()
        entries = ET.fromstring(page.content).findall(ATOM + 'entry')
        if not entries:
            raise RuntimeError(f'The {section} feed is empty')
        oldest = date.today() - datetime.timedelta(days=NBR_DAYS)

        candidates = []
        for entry in entries:
            link = next((l.get('href') for l in entry.findall(ATOM + 'link')
                         if l.get('rel', 'alternate') == 'alternate'), None)
            published = entry.findtext(ATOM + 'published', '')[:10]
            if link and published and date.fromisoformat(published) >= oldest:
                authors = [a.findtext(ATOM + 'name', '') for a in entry.findall(ATOM + 'author')]
                candidates.append({
                    'link': link,
                    'title': entry.findtext(ATOM + 'title', '').strip(),
                    'authors': ' ; '.join(a for a in authors if a),
                    'html': entry.findtext(ATOM + 'content', ''),
                })
        return candidates

    def load(self, candidate):
        soup = BeautifulSoup(candidate['html'], 'html.parser')
        for tag in soup.select('figure, .fine-print'):
            tag.decompose()
        paragraphs = [' '.join(p.get_text().split()) for p in soup.find_all('p')]
        text = '\n'.join(p for p in paragraphs if p and not BOILERPLATE.search(p))
        return {**candidate, 'text': text, 'source': CONVERSATION + ' (CC BY-ND), extraits',
                'percentage': conversation_percentage}

def select_article(source, candidates, selected, ignored_links):
    """First candidate that has text and is not about a story already selected."""
    nbr_without_text = 0
    for candidate in candidates[:NBR_CANDIDATES]:
        link = candidate['link']
        try:
            article = source.load(candidate)
            article['summary'] = get_summary(article['text'], article['percentage'])
        except ValueError:
            logger.warning(f'No text to summarize in {link}')
            ignored_links.add(link)
            nbr_without_text += 1
            continue
        except Exception:
            logger.exception(f'Skipping article {link}')
            nbr_without_text += 1
            continue

        similar = next((other for other in selected if get_similarity(article, other) >= SAME_STORY_THRESHOLD), None)
        if similar:
            logger.info(f'Same story ({get_similarity(article, similar):.2f}): skipping {link}, '
                        f'already have {similar["link"]}')
            continue
        return article

    if nbr_without_text >= 2 and nbr_without_text == len(candidates[:NBR_CANDIDATES]):
        raise RuntimeError('No article could be read: the site may be blocking the script')
    return None

def select_articles(sent_links):
    """One article per category, and the names of the sources that did not work."""
    sources = {TWENTY: TwentyMinutes(), CONVERSATION: Conversation()}
    selected, failed = [], []
    ignored_links = set(sent_links)

    for category in CATEGORIES:
        for name in category['sources']:
            try:
                candidates = [c for c in sources[name].get_candidates(category[name])
                              if c['link'] not in ignored_links]
                article = select_article(sources[name], candidates, selected, ignored_links)
            except Exception:
                # A broken source must not prevent the other from being used
                logger.exception(f'{name} unavailable for {category["name"]}')
                if name not in failed:
                    failed.append(name)
                continue
            if article:
                article['category'] = category['name']
                selected.append(article)
                ignored_links.add(article['link'])
                logger.info(f'{category["name"]}: {article["link"]}')
                break
        else:
            logger.info(f'{category["name"]}: no new article')
    return selected, failed

def get_today_date():
    today = date.today()
    day = str(today.day)
    month = months[today.month - 1]
    year = str(today.year)

    return day, month, year

def get_short_today_date():
    now = datetime.datetime.now()
    today = str(now.strftime("%d/%m/%Y %H:%M:%S"))
    return today

def get_subject():
    day, month, year = get_today_date()
    subject = "L'actu du jour - " + ('1er' if day == '1' else day) + ' ' + month + ' ' + year
    return subject

def get_plain_article(article):
    lines = [article['category'].upper(), article['title'], article['summary'], '']
    if article['authors']:
        lines.append('Auteur(s) : ' + article['authors'])
    lines.append('Source : ' + article['source'] + ' - ' + article['link'])
    return '\n'.join(lines)

def get_html_article(article):
    paragraphs = ''
    for paragraph in article['summary'].split('\n'):
        paragraph = html.escape(paragraph.strip())
        # Quotations are in italics, in addition to their quotation marks
        paragraph = re.sub(r'«[^«»]*»', lambda quote: f'<em>{quote.group()}</em>', paragraph)
        paragraphs += f'<p style="margin:0 0 10px">{paragraph}</p>'
    credits = html.escape(article['source'])
    if article['authors']:
        credits = html.escape(article['authors']) + '<br>' + credits
    link = html.escape(article['link'])
    return (f'<p style="font-size:13px;font-weight:bold;color:#a33a00;margin:32px 0 2px">{html.escape(article["category"])}</p>'
            f'<h2 style="font-size:19px;line-height:1.3;margin:0 0 10px">'
            f'<a href="{link}" style="color:#0b57a4;text-decoration:none">{html.escape(article["title"])}</a></h2>'
            f'{paragraphs}<p style="font-size:13px;color:#666666;margin:0">{credits}</p>')

def get_email_contents(subject, articles, failed, note=UNSUBSCRIBE_NOTE):
    """The same digest as plain text and as HTML."""
    warning = 'Source(s) indisponible(s) aujourd\'hui : ' + ', '.join(failed) if failed else ''

    separator = '\n\n' + '-'*72 + '\n\n'
    plain = separator.join(filter(None, [f'{AI_TAG} {DIGEST_NOTE}', *map(get_plain_article, articles), warning, note]))

    body = (f'<h1 style="font-size:22px;margin:0 0 8px">{html.escape(subject)}</h1>'
            f'<p style="font-size:14px;font-weight:bold;color:#1e6b3a;margin:0 0 6px">{AI_TAG}</p>'
            f'<p style="font-size:13px;color:#666666;margin:0">{DIGEST_NOTE}</p>'
            + ''.join(map(get_html_article, articles)))
    if warning:
        body += f'<p style="margin:28px 0 0;color:#a33a00">{html.escape(warning)}</p>'
    if note:
        body += f'<p style="font-size:13px;color:#666666;margin:32px 0 0">{note}</p>'
    page = ('<!DOCTYPE html><html lang="fr"><body style="margin:0;padding:16px">'
            '<div style="max-width:640px;margin:0 auto;font-family:Arial,sans-serif;'
            f'font-size:16px;line-height:1.5">{body}</div></body></html>')
    return plain, page

def send_email(recipient_email_address, subject, plain, page):
    email_address = os.environ.get("GMAIL_ADDRESS")
    email_password = os.environ.get("GMAIL_PASSWORD")

    msg = EmailMessage()
    msg['Subject'] = subject
    msg['From'] = formataddr((SENDER_NAME, email_address))
    msg['To'] = recipient_email_address
    msg.set_content(plain)
    if page:
        msg.add_alternative(page, subtype='html')

    with smtplib.SMTP_SSL('smtp.gmail.com', 465, timeout=30) as smtp:
        smtp.login(email_address, email_password)
        smtp.send_message(msg)
        logger.info('Email accepted by Gmail')

def get_recipient_email_addresses():
    with open('recipients.txt') as f:
        return [line.strip().rstrip(',') for line in f if line.strip()]

def is_unsubscribe_request(message):
    """True if the subject is STOP, or if the reply starts with STOP."""
    request = re.compile(r'\W*(stop|désinscription|désabonnement|unsubscribe)\b', re.IGNORECASE)
    if request.match(message['Subject'] or ''):
        return True

    body = message.get_body(('plain', 'html'))
    if body is None:
        return False
    text = body.get_content()
    if body.get_content_type() == 'text/html':
        text = BeautifulSoup(text, 'html.parser').get_text('\n')

    # Only the first lines written by the person: the quoted digest also contains the word STOP
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    for line in lines[:3]:
        if re.match(r'>|-{2,}|_{2,}|(de|from|le|on)\b.*(:|@|écrit|wrote)', line, re.IGNORECASE):
            return False
        if request.match(line) and len(line.split()) <= 6:
            return True
    return False

def get_gmail_folders(imap):
    """"All mail" and "Spam": their name depends on the language, but not their flag."""
    folders = []
    for line in imap.list()[1]:
        match = re.match(rb'\((.*?)\) ".*?" (.+)$', line)
        if match and re.search(rb'\\(All|Junk)\b', match.group(1)):
            folders.append(match.group(2).decode())
    return folders or ['INBOX']

def get_unsubscribed(recipient_email_addresses):
    """Recipients who asked to stop, according to the emails received by GMAIL_ADDRESS."""
    unsubscribed = set()
    with imaplib.IMAP4_SSL('imap.gmail.com', timeout=30) as imap:
        imap.login(os.environ['GMAIL_ADDRESS'], os.environ['GMAIL_PASSWORD'])

        folders = get_gmail_folders(imap)
        for folder in folders:
            status, _ = imap.select(folder, readonly=True)
            if status != 'OK':
                raise RuntimeError('Could not open a Gmail folder')
            for address in recipient_email_addresses:
                if address in unsubscribed:
                    continue
                status, data = imap.search(None, 'FROM', f'"{address}"')
                if status != 'OK':
                    raise RuntimeError('Could not search the Gmail account')
                for number in data[0].split():
                    parts = imap.fetch(number, '(BODY.PEEK[])')[1]
                    message = email.message_from_bytes(parts[0][1], policy=email.policy.default)
                    sender = parseaddr(message['From'] or '')[1]
                    if sender.lower() == address.lower() and is_unsubscribe_request(message):
                        unsubscribed.add(address)
                        break
    return unsubscribed

def remove_unsubscribed(recipient_email_addresses):
    for attempt in range(3):
        try:
            unsubscribed = get_unsubscribed(recipient_email_addresses)
            break
        except Exception as error:
            # The message is not logged, it could contain an address
            logger.warning(f'Could not read the STOP requests ({type(error).__name__})')
            time.sleep(5 * attempt)
    else:
        raise RuntimeError('STOP requests could not be read: nothing was sent, to respect them')
    logger.info(f'{len(unsubscribed)} unsubscribed recipient(s) out of {len(recipient_email_addresses)}')
    return [address for address in recipient_email_addresses if address not in unsubscribed]

def send_all_emails(recipient_email_addresses, subject, plain, page):
    nbr_failures = 0

    # One bad address must not prevent the others from receiving the email
    for i, recipient_email_address in enumerate(recipient_email_addresses, 1):
        try:
            send_email(recipient_email_address, subject, plain, page)
        except smtplib.SMTPAuthenticationError:
            raise RuntimeError('Gmail refused the login: check GMAIL_ADDRESS and GMAIL_PASSWORD') from None
        except Exception as error:
            # The address is not logged: GitHub logs of a public repo are public
            logger.error(f'Email to recipient {i} failed ({type(error).__name__})')
            nbr_failures += 1

    if nbr_failures == len(recipient_email_addresses):
        raise RuntimeError('No email could be sent')

def download_language_data():
    """Download the NLTK data on the first run."""
    for path, name in (('corpora/stopwords', 'stopwords'), ('tokenizers/punkt_tab', 'punkt_tab')):
        try:
            nltk.data.find(path)
        except LookupError:
            if not nltk.download(name, quiet=True):
                raise RuntimeError(f'Could not download the NLTK data: {name}')

def check_configuration(debug=False):
    required = ['GMAIL_ADDRESS', 'GMAIL_PASSWORD'] + (['DEBUG_EMAIL'] if debug else [])
    missing = [name for name in required if not os.environ.get(name)]
    if missing:
        raise RuntimeError('Missing setting(s): ' + ', '.join(missing))
    if not debug and not get_recipient_email_addresses():
        raise RuntimeError('No recipient: check recipients.txt, or the RECIPIENTS secret on GitHub')
    os.makedirs('articles', exist_ok=True)
    os.makedirs('summaries', exist_ok=True)

def process(debug=False, once_a_day=False):
    """In debug mode, only DEBUG_EMAIL receives the digest and the memory of sent articles is not used."""
    logger.info(f'Running project on {get_short_today_date()}...')
    if once_a_day and get_sent_marker() in get_sent_lines():
        logger.info('The digest of the day was already sent')
        return

    check_configuration(debug)
    download_language_data()
    recipients = remove_unsubscribed(get_recipient_email_addresses())
    if debug:
        recipients = [os.environ['DEBUG_EMAIL']]
    if not recipients:
        logger.info('Everyone has unsubscribed, no email sent')
        return

    sent_links = [] if debug else get_sent_links()
    articles, failed = select_articles(sent_links)

    if not articles:
        if failed:
            raise RuntimeError('Nothing to send, unavailable: ' + ', '.join(failed))
        logger.info('No new article, no email sent')
        return

    for article in articles:
        save_text('articles', article['title'], '', f'{article["title"]}\n{article["link"]}\n\n{article["text"]}')
        save_text('summaries', article['title'], '_summarized', get_plain_article(article))

    subject = ('[TEST] ' if debug else '') + get_subject()
    send_all_emails(recipients, subject, *get_email_contents(subject, articles, failed))

    if not debug:
        save_sent_links(sent_links + [article['link'] for article in articles])

if __name__ == "__main__" :
    parser = argparse.ArgumentParser(description='Send the daily news digest')
    parser.add_argument('--debug', action='store_true',
                        help='send the latest articles to DEBUG_EMAIL only, without marking them as sent')
    parser.add_argument('--once-a-day', action='store_true',
                        help='do nothing if the digest of the day was already sent')
    args = parser.parse_args()

    load_dotenv()
    logging.basicConfig(level=logging.INFO)

    process(debug=args.debug, once_a_day=args.once_a_day)