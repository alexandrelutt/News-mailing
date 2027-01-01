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
    first_ok_idx = min(math.ceil(proportion), len(weights) - 1)
    optimal_weight = sorted_weights[first_ok_idx]
    return optimal_weight

def get_sentence_infos(text, percentage):
    sentence_list = nltk.sent_tokenize(text)
    X = TfidfVectorizer(tokenizer=get_lemmatized_tokens, stop_words=stopwords.words('french')).fit_transform(sentence_list)
    sentences_tfid_weights = [get_average_tfid_value(X[i].toarray()[0]) for i in range(X.shape[0])]
    sentence_treshold = get_sentence_treshold(sentences_tfid_weights, percentage)
    return sentence_list, X, sentences_tfid_weights, sentence_treshold

def get_article_from_filename(link):
    req = Request(link, headers={'User-Agent': 'XYZ/3.0'})
    webpage = urlopen(req, timeout=10).read()
    soup = BeautifulSoup(webpage, 'html.parser')

    title = soup.find_all("title")[0].get_text()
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
            f.writelines(data.get_text() + '\n')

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
    sentence_list, X, sentences_tfid_weights, sentence_treshold = get_sentence_infos(text, percentage)
    summary = '        '
    last_idx_picked = -2
    for i in range(X.shape[0]):
        if sentences_tfid_weights[i] >= sentence_treshold:
            if last_idx_picked == (i-1):
                summary += ' '
            else:
                summary += '\n       '
            last_idx_picked = i
            summary += sentence_list[i]
    summary = summary[1:]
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
        found_dated_link = True
        if 'direct' in link or link in links or link in sent_links:
            continue
        if datetime.datetime.strptime(match.group(1), '%Y%m%d').date() >= oldest:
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
    paragraphs = [p.get_text(' ', strip=True) for p in soup.find_all('p')]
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

    with smtplib.SMTP_SSL('smtp.gmail.com', 465) as smtp:
        smtp.login(email_address, email_password)
        smtp.send_message(msg)
        logger.info('Email succesfully sent!')

def get_recipient_email_addresses():
    with open('recipients.txt') as f:
        return [line.strip().rstrip(',') for line in f if line.strip()]

def send_all_emails(subject, content):
    recipient_email_addresses = get_recipient_email_addresses()

    for recipient_email_address in recipient_email_addresses:
        send_email(recipient_email_address, subject, content)

def process():
    logger.info(f'Running project on {get_short_today_date()}...')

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
        send_all_emails(get_subject(), separator.join(summaries))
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