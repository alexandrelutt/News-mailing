import os
import re
import string
import math
import nltk
import smtplib
import requests
import datetime
import xml.etree.ElementTree as ET
from dotenv import load_dotenv
import logging

logger = logging.getLogger(__name__)

from bs4 import BeautifulSoup
from datetime import date
from urllib.parse import urljoin
from urllib.request import Request, urlopen
from email.message import EmailMessage
from sklearn.feature_extraction.text import TfidfVectorizer
from nltk.corpus import stopwords

SENT_LINKS_FILE = 'sent_links.txt'
CONVERSATION_FEED = 'https://theconversation.com/fr/international/articles.atom'
DIGEST_NOTE = ('Extraits des articles originaux. Les passages entre « » sont des propos '
               "ou des titres cités par l'article.")
ATOM = '{http://www.w3.org/2005/Atom}'

def get_preprocessed(text):
    text = text.lower()
    for ponctuation in string.punctuation:
        text = text.replace(ponctuation, '')
    return text

def get_lemmatized_tokens(text):
    text = get_preprocessed(text)
    words = nltk.word_tokenize(text)
    return [nltk.stem.WordNetLemmatizer().lemmatize(word) for word in words]

def get_average_tfid_value(X_i):
    sum = 0
    n = 0
    for j in range(len(X_i)):
        if X_i[j] != 0:
            sum += X_i[j]
            n += 1
    return sum/n if n else 0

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
    X = TfidfVectorizer(tokenizer=get_lemmatized_tokens, stop_words=stopwords.words('french')).fit_transform(sentence_list)
    sentences_tfid_weights = [get_average_tfid_value(X[i].toarray()[0]) for i in range(X.shape[0])]
    sentence_treshold = get_sentence_treshold(sentences_tfid_weights, percentage)
    return sentence_list, X, sentences_tfid_weights, sentence_treshold

def get_article_from_filename(link):
    req = Request(link, headers={'User-Agent': 'XYZ/3.0'})
    webpage = urlopen(req, timeout=10).read()
    soup = BeautifulSoup(webpage, 'html.parser')

    title = ' '.join(soup.find_all("title")[0].get_text().split())
    filename = re.sub(r'[^\w-]+', '_', title).strip('_')[:80]
    return filename, title, soup

def save_article(filename, title, link, soup):
    f = open('articles/' + filename + '.txt', 'w', encoding='utf-8')

    f.writelines(title + '\n')
    f.writelines(link + '\n\n')

    has_seen_a_lire_aussi = False
    for data in soup.find_all("p")[2:]:
        if 'À lire aussi' in data.get_text():
            has_seen_a_lire_aussi = True
        if not has_seen_a_lire_aussi:
            f.writelines(' '.join(data.get_text().split()) + '\n')

    f.close()

def get_and_save_article(link):
    filename, title, soup = get_article_from_filename(link)
    save_article(filename, title, link, soup)
    return title, filename 

def get_raw_text_from(filename):
    document = open('articles/' + filename + '.txt', 'r', encoding='utf-8')
    text = document.read()
    document.close()
    return text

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
    previous = None
    for i in sorted(picked):
        start, end = spans[i]
        sentence = sentence_list[i]
        follows = previous == i - 1
        for quote in quote_of.get(i, []):
            opened_before = quote[0] < start
            closed_after = quote[1] > end
            if opened_before and not (follows and quote in quote_of.get(previous, [])):
                sentence = '« ' + sentence
            if closed_after and i + 1 not in picked:
                sentence += ' »'
        if any(quote[0] < end and quote[1] > start and (quote[1] <= end or i + 1 not in picked)
               for quote in unknown_speaker):
            sentence += ' [auteur de la citation non précisé]'
        if previous is None:
            summary += '       '
        else:
            summary += ' ' if follows else ' [...]\n       '
        summary += sentence
        previous = i
    return summary

def save_summary(filename, summary):
    f = open('summaries/' + filename + '_summarized.txt', 'w', encoding='utf-8')
    f.writelines(summary)
    f.close()

def get_summary_from_article(filename, title):
    text = get_raw_text_from(filename)
    title = text.split('\n')[0]
    source = text.split('\n')[1]

    text = '\n'.join(text.split('\n')[3:])

    summary = get_summary(text)
    summary = title + '\n' + summary + '\n\n' + 'Source : ' + source
    save_summary(filename, summary)

    return summary

def get_sent_links():
    if not os.path.exists(SENT_LINKS_FILE):
        return []
    with open(SENT_LINKS_FILE, encoding='utf-8') as f:
        return [line.strip() for line in f if line.strip()]

def save_sent_links(links):
    with open(SENT_LINKS_FILE, 'w', encoding='utf-8') as f:
        f.write('\n'.join(links[-500:]) + '\n')

def get_links_from_main_url(url, sent_links=(), days=3):
    page = requests.get(url, timeout=10)
    page.raise_for_status()
    soup = BeautifulSoup(page.text, 'html.parser')
    oldest = date.today() - datetime.timedelta(days=days)

    found_dated_link = False
    links = []
    for a in soup.find_all('a', href=True):
        link = urljoin(url, a['href']).split('#')[0].split('?')[0]
        match = re.search(r'20minutes\.fr/monde/.*?(20\d{6})-', link)
        if not match:
            continue
        try:
            published = datetime.datetime.strptime(match.group(1), '%Y%m%d').date()
        except ValueError:
            continue
        found_dated_link = True
        if re.search(r'-direct(-|$)', link) or link in links or link in sent_links:
            continue
        if published >= oldest:
            links.append(link)

    if not found_dated_link:
        raise RuntimeError('No dated article link found: the site may have changed or blocked the request')
    return links[:nbr_articles]

def get_conversation_articles(sent_links=(), days=3):
    page = requests.get(CONVERSATION_FEED, timeout=20)
    page.raise_for_status()
    entries = ET.fromstring(page.content).findall(ATOM + 'entry')
    if not entries:
        raise RuntimeError('The Conversation feed is empty')
    oldest = date.today() - datetime.timedelta(days=days)

    articles = []
    for entry in entries:
        link = next((l.get('href') for l in entry.findall(ATOM + 'link')
                     if l.get('rel', 'alternate') == 'alternate'), None)
        published = entry.findtext(ATOM + 'published', '')[:10]
        if not link or not published or link in sent_links:
            continue
        if date.fromisoformat(published) >= oldest:
            authors = [a.findtext(ATOM + 'name', '') for a in entry.findall(ATOM + 'author')]
            articles.append({
                'link': link,
                'title': entry.findtext(ATOM + 'title', '').strip(),
                'authors': ' ; '.join(a for a in authors if a),
                'html': entry.findtext(ATOM + 'content', ''),
            })
    return articles[:nbr_conversation_articles]

def get_conversation_summary(article):
    soup = BeautifulSoup(article['html'], 'html.parser')
    for tag in soup.select('figure, .fine-print'):
        tag.decompose()
    paragraphs = [' '.join(p.get_text().split()) for p in soup.find_all('p')]
    text = '\n'.join(p for p in paragraphs if p and not p.lower().startswith('à lire aussi'))

    summary = get_summary(text, conversation_percentage)
    return (article['title'] + '\n' + summary + '\n\nAuteur(s) : ' + article['authors']
            + '\nSource : The Conversation (CC BY-ND), extraits - ' + article['link'])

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
    subject = 'Your (short) daily news - ' + day + ' ' + month + ' ' + year
    return subject

def summarize_20minutes(link):
    title, filename = get_and_save_article(link)
    return get_summary_from_article(filename, title)

def summarize_all(articles, get_link, summarize):
    summaries = []
    used_links = []

    for article in articles:
        link = get_link(article)
        try:
            summaries.append(summarize(article))
            used_links.append(link)
        except ValueError:
            # No usable text (video, paywall...): remember it so it is not retried
            logger.warning(f'No text to summarize in {link}')
            used_links.append(link)
        except Exception:
            logger.exception(f'Skipping article {link}')

    if articles and not used_links:
        raise RuntimeError('None of the articles could be fetched')
    if len(articles) > 1 and not summaries:
        raise RuntimeError('No article had any text: the site may be blocking the script')
    return summaries, used_links

def get_20minutes_content(sent_links):
    links = get_links_from_main_url('https://www.20minutes.fr/actu-generale', sent_links)
    return summarize_all(links, lambda link: link, summarize_20minutes)

def get_conversation_content(sent_links):
    articles = get_conversation_articles(sent_links)
    return summarize_all(articles, lambda article: article['link'], get_conversation_summary)

def send_email(recipient_email_address, subject, content):
    email_address = os.environ.get("GMAIL_ADDRESS")
    email_password = os.environ.get("GMAIL_PASSWORD")

    msg = EmailMessage()
    msg['Subject'] = subject
    msg['From'] = email_address
    msg['To'] = recipient_email_address
    msg.set_content(content)

    with smtplib.SMTP_SSL('smtp.gmail.com', 465, timeout=30) as smtp:
        smtp.login(email_address, email_password)
        smtp.send_message(msg)
        logger.info('Email successfully sent!')

def get_recipient_email_addresses():
    with open('recipients.txt') as f:
        return [line.strip().rstrip(',') for line in f if line.strip()]

def send_all_emails(subject, content):
    recipient_email_addresses = get_recipient_email_addresses()
    nbr_failures = 0

    # One bad address must not prevent the others from receiving the email
    for i, recipient_email_address in enumerate(recipient_email_addresses, 1):
        try:
            send_email(recipient_email_address, subject, content)
        except smtplib.SMTPAuthenticationError:
            raise RuntimeError('Gmail refused the login: check GMAIL_ADDRESS and GMAIL_PASSWORD') from None
        except Exception as error:
            # The address is not logged: GitHub logs of a public repo are public
            logger.error(f'Email to recipient {i} failed ({type(error).__name__})')
            nbr_failures += 1

    if nbr_failures == len(recipient_email_addresses):
        raise RuntimeError('No email could be sent')

def check_configuration():
    missing = [name for name in ('GMAIL_ADDRESS', 'GMAIL_PASSWORD') if not os.environ.get(name)]
    if missing:
        raise RuntimeError('Missing setting(s): ' + ', '.join(missing))
    if not get_recipient_email_addresses():
        raise RuntimeError('No recipient: check recipients.txt, or the RECIPIENTS secret on GitHub')
    os.makedirs('articles', exist_ok=True)
    os.makedirs('summaries', exist_ok=True)

def process():
    logger.info(f'Running project on {get_short_today_date()}...')

    check_configuration()

    sources = {
        '20 Minutes': get_20minutes_content,
        'The Conversation': get_conversation_content,
    }
    sent_links = get_sent_links()
    summaries, used_links, failed = [], [], []

    # A broken source must not prevent the others from being sent
    for name, get_source_content in sources.items():
        try:
            source_summaries, source_links = get_source_content(sent_links)
            summaries += source_summaries
            used_links += source_links
            logger.info(f'{name}: {len(source_summaries)} article(s)')
        except Exception:
            logger.exception(f'Source unavailable: {name}')
            failed.append(name)

    if failed and not summaries:
        raise RuntimeError('Nothing to send, unavailable: ' + ', '.join(failed))

    if summaries:
        if failed:
            summaries.append('Source(s) unavailable today: ' + ', '.join(failed))
        separator = '\n\n' + '-'*72 + '\n\n'
        send_all_emails(get_subject(), separator.join([DIGEST_NOTE] + summaries))
    else:
        logger.info('No new article, no email sent')

    if used_links:
        save_sent_links(sent_links + used_links)

if __name__ == "__main__" :
    load_dotenv()
    logging.basicConfig(level=logging.INFO)

    months = ['Janvier', 'Février',
              'Mars', 'Avril',
              'Mai', 'Juin',
              'Juillet', 'Août',
              'Septembre', 'Octobre',
              'Novembre', 'Décembre'
             ]

    extraction_percentage = 0.6
    nbr_articles = 5
    conversation_percentage = 0.15 # share of sentences kept (these articles are long)
    nbr_conversation_articles = 3

    process()