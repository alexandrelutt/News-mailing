"""Find out which kind of email a mail provider refuses.

uv run python check_delivery.py someone@orange.fr

Sends up to 3 emails to this address only, from the simplest to the real digest, and looks for
a rejection in the Gmail account after each one. Stops at the first rejection.
"""
import imaplib
import os
import re
import sys
import time

from dotenv import load_dotenv

import main

WAIT = 90 # seconds to wait for a rejection

def get_rejections():
    """Rejection messages received by the Gmail account: {(folder, uid): content}."""
    rejections = {}
    with imaplib.IMAP4_SSL('imap.gmail.com', timeout=30) as imap:
        imap.login(os.environ['GMAIL_ADDRESS'], os.environ['GMAIL_PASSWORD'])
        for folder in main.get_gmail_folders(imap):
            imap.select(folder, readonly=True)
            uids = imap.uid('search', None, 'FROM', '"mailer-daemon"')[1][0].split()
            for uid in uids[-10:]:
                parts = imap.uid('fetch', uid, '(BODY.PEEK[])')[1]
                rejections[folder, uid] = parts[0][1].decode('utf-8', 'replace')
    return rejections

def is_accepted(address, subject, plain, page):
    known = set(get_rejections())
    main.send_email(address, subject, plain, page)
    deadline = time.time() + WAIT
    while time.time() < deadline:
        time.sleep(10)
        for key, content in get_rejections().items():
            if key not in known and address.lower() in content.lower():
                reason = re.search(r'\b[45]\d\d[ -][45]\.\d+\.\d+ [^\r\n]*', content)
                print('   REJECTED:', reason.group() if reason else 'see the Gmail inbox')
                return False
    print(f'   No rejection after {WAIT} seconds')
    return True

def check(address):
    articles, failed = main.select_articles([])
    subject = main.get_subject()
    short = 'Bonjour, est-ce que tu reçois bien ce message ? Merci, Alexandre'
    emails = [
        ('a short personal message', 'Petit test', short, None,
         'The sending address itself is blocked, whatever the content.'),
        ('the digest without the STOP line', subject, *main.get_email_contents(subject, articles, failed, note=''),
         'The content of the digest is blocked.'),
        ('the complete digest', subject, *main.get_email_contents(subject, articles, failed),
         'The STOP line is what gets the digest blocked.'),
    ]
    for number, (name, title, plain, page, conclusion) in enumerate(emails, 1):
        print(f'{number}/3 Sending {name}...')
        if not is_accepted(address, title, plain, page):
            print('\nRESULT:', conclusion)
            return
    print('\nRESULT: nothing was rejected. Check that the 3 emails arrived, including in the spam folder.')

if __name__ == '__main__':
    if len(sys.argv) != 2 or '@' not in sys.argv[1]:
        sys.exit('Usage: uv run python check_delivery.py someone@orange.fr')
    load_dotenv()
    main.download_language_data()
    check(sys.argv[1])
