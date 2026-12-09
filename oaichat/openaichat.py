# -*- coding: utf-8 -*-

###########################################################
# The GPT-3 OpenAI chatbot class definition. Executes a local
# text based chatbot interface using the GPT-3 chatbot.
#
# Syntax:
#    python3 openaichat.py
#
# Author: Erik Billing, University of Skovde
# Created: June 2022.
# License: Copyright reserved to the author.
###########################################################
import codecs
from datetime import datetime
import json
import os
import re
import sys
from threading import Thread
import dotenv
from oaichat.oairesponse import OaiResponse

dotenv.load_dotenv()

if sys.version_info[0] < 3:
  raise ImportError('OpenAI Chat requires Python 3')

import openai
from openai import OpenAI

TOPIC_KEYWORDS = {
    'navigation': [
        r'\boù\b',
        r'\bsalle',
        r'\bamphi',
        r'\bbâtiment',
        r'\bétage',
        r'\bsous-sol',
        r'\brdc\b',
        r'\btoilettes',
        r'\bsanitaire',
        r'\bcafét',
        r'\bbibliothèque',
        r'\bhall\b',
        r'\baccueil',
        r'\ball[ée]r\b',
        r'\btrouver\b',
        r'\bplan\b',
        r'\bn\d{3}\b',
        r'\bs\d{3}\b',
        r'\b0\d{3}\b',
    ],
    'enseignants': [
        r'\bprof',
        r'\benseignant',
        r'\bdirecteur',
        r'\bresponsable',
        r'\bchercheur',
        r'\bqui\b',
        r'\bandré\b',
        r'\bchaniaud\b',
        r'\beyraud\b',
        r'\bfavier\b',
        r'\bjauze\b',
        r'\ble blanc\b',
        r'\blegrand\b',
        r'\bletouzé\b',
        r'\blespinet\b',
        r'\bpesquet\b',
        r'\bplacin\b',
        r'\bsalotti\b',
        r'\bsaracco\b',
        r'\bailane\b',
    ],
    'programme': [
        r'\bcours\b',
        r'\bprogramme',
        r'\bmatière',
        r'\bsemestre',
        r'\b1a\b',
        r'\b2a\b',
        r'\b3a\b',
        r'\bannée',
        r'\bspécialisation',
        r'\bparcours',
        r'\boption',
        r'\bstage',
        r'\bects\b',
        r'\bia\b',
        r'\bintelligence artificielle',
        r'\brobotique',
        r'\bergonomie',
        r'\bux\b',
        r'\bdiplôme',
        r'\bformation',
    ],
    'projets': [
        r'\bprojet',
        r'\btranspromotion',
        r'\btransdisciplinaire',
        r'\bp2i\b',
        r'\bpepper\b',
        r'\bprogrammé',
        r'\bdéveloppé',
        r'\bfabriqué',
        r'\bconçu\b',
    ],
    'jpo': [
        r'\bjpo\b',
        r'\bportes ouvertes',
        r'\bconférence',
        r'\bvisite',
        r'\bheure',
        r'\bhoraire',
        r'\bfin\b',
        r'\bprogramme',
        r'\bplanning\b',
        r'\bstand',
        r'\baujourd\'?hui\b',
        r'\bjournée\b',
        r'\bce matin\b',
        r'\bcet après-midi\b',
        r'\bmaintenant\b',
        r'\ben ce moment\b',
        r'\bactivité',
        r'\banimation',
        r'\bse passe\b',
    ],
    'ecole': [
        r'\bécole',
        r'\bensc\b',
        r'\bcognitique',
        r'\binp\b',
        r'\badmission',
        r'\bconcours',
        r'\bprépa',
        r'\balternance',
        r'\bcontrat de pro',
        r'\bdébouché',
        r'\bmétier',
        r'\bsalaire',
        r'\bcampus',
        r'\btalence',
        r'\bpessac',
        r"\bcombien d'années",
    ],
}

ROUTER_PROMPT = """Tu es un filtre d'entrée pour Pepper, le robot humanoïde d'accueil de l'ENSC (École Nationale Supérieure de Cognitique).
Tu reçois la transcription brute du micro en Journée Portes Ouvertes (environnement bruyant avec des passants qui discutent à côté).

Règles strictes :
1. Si la transcription contient une salutation, une question ou une réponse adressée au robot (seule ou mélangée avec une discussion voisine), extrais et nettoie UNIQUEMENT la partie destinée à Pepper, sans y répondre.
2. Si toute la transcription est uniquement une discussion entre tiers à côté (aucune adresse au robot, aucun lien avec l'école/les études/le robot, et ne répond pas à la dernière phrase de Pepper), réponds UNIQUEMENT : IGNORE
3. Ne réponds jamais à la question, renvoie uniquement la question nettoyée ou IGNORE."""


class OaiChat:

  def __init__(self, user='default', prompt=None):
    self.log = None
    self.prompts_dir = os.path.dirname(os.path.abspath(__file__))
    self.subprompts = self.loadSubPrompts()
    self.reset(user, prompt)
    self.client = OpenAI(
        api_key=os.getenv('OPENAI_KEY'), base_url='https://api.groq.com/openai/v1'
    )

  def reset(self, user, prompt=None):
    self.user = user
    self.history = self.loadPrompt(prompt or os.getenv('OPENAI_PROMPTFILE'))
    self.resetRequestLog()

  def resetRequestLog(self):
    pass

  def loadSubPrompts(self):
    """Charge en mémoire tous les fichiers <theme>.prompt présents dans oaichat/."""
    loaded = {}
    for topic in TOPIC_KEYWORDS.keys():
      path = os.path.join(self.prompts_dir, topic + '.prompt')
      if os.path.isfile(path):
        with codecs.open(path, encoding='utf-8') as f:
          loaded[topic] = f.read().strip()
        print('Loaded subprompt:', path)
      else:
        print('WARNING: Subprompt not found:', path)
    return loaded

  def selectSubPrompts(self, inputText, recent_turns):
    """Sélectionne uniquement les sous-prompts pertinents selon la question et le dernier échange."""
    last_user = ''
    for msg in reversed(recent_turns):
      if msg.get('role') == 'user':
        last_user = msg.get('content', '')
        break

    context_text = (last_user + ' ' + inputText).lower()
    matched = []
    for topic, patterns in TOPIC_KEYWORDS.items():
      if topic in self.subprompts and any(
          re.search(pat, context_text) for pat in patterns
      ):
        matched.append(self.subprompts[topic])

    # Repli sur 'ecole' + 'jpo' si la question est très générale
    if not matched:
      for fallback_topic in ('ecole', 'jpo'):
        if fallback_topic in self.subprompts:
          matched.append(self.subprompts[fallback_topic])

    return '\n\n'.join(matched)

  def filterAndExtract(self, rawText):
    """Filtre les discussions externes et extrait uniquement la requête destinée à Pepper."""
    last_bot = ''
    for msg in reversed(self.history[1:]):
      if msg.get('role') == 'assistant':
        last_bot = msg.get('content', '')
        break

    user_payload = (
        f'Dernière phrase de Pepper : "{last_bot}"\nTranscription captée :'
        f' "{rawText}"'
        if last_bot
        else f'Transcription captée : "{rawText}"'
    )

    try:
      res = self.client.chat.completions.create(
          model='openai/gpt-oss-20b',
          messages=[
              {'role': 'system', 'content': ROUTER_PROMPT},
              {'role': 'user', 'content': user_payload},
          ],
          reasoning_effort='low',
          temperature=0.0,
          max_tokens=150,
      )
      cleaned = res.choices[0].message.content.strip().strip('"')
      if cleaned == 'IGNORE' in cleaned:
        return None
      return cleaned
    except Exception as ex:
      print('Router failed, falling back to raw text:', ex)
      return rawText

  def respond(self, inputText):
    start = datetime.now()
    self.moderation = None

    # Prompt de base (règles générales dans openai.prompt) + échanges précédents
    base_prompt = (
        self.history[0]['content']
        if self.history and self.history[0].get('role') == 'system'
        else ''
    )
    past_turns = self.history[1:] if base_prompt else self.history
    recent_turns = past_turns[-8:]

    # Ajout dynamique des sous-prompts correspondants
    dynamic_context = self.selectSubPrompts(inputText, recent_turns)
    full_system_prompt = (
        base_prompt + '\n\n' + dynamic_context
        if dynamic_context
        else base_prompt
    )

    messages_to_send = (
        [{'role': 'system', 'content': full_system_prompt}]
        + recent_turns
        + [{'role': 'user', 'content': inputText}]
    )

    response = None
    try:
      response = self.client.chat.completions.create(
          model='openai/gpt-oss-120b',
          messages=messages_to_send,
          max_tokens=800,
          reasoning_effort='low',  # Réduit le temps de réflexion (latence minimale)
          temperature=0.6,
      )
    except Exception as ex:
      print('Primary model failed, trying fallback:', ex)
      response = self.client.chat.completions.create(
          model='openai/gpt-oss-20b',
          messages=messages_to_send,
          reasoning_effort='low',
          max_tokens=800,
      )

    r = OaiResponse(response.model_dump_json())
    reply_text = r.getText()

    updated_turns = (
        past_turns
        + [
            {'role': 'user', 'content': inputText},
            {'role': 'assistant', 'content': reply_text},
        ]
    )[-8:]
    self.history = (
        [{'role': 'system', 'content': base_prompt}] + updated_turns
        if base_prompt
        else updated_turns
    )

    print('Request delay', datetime.now() - start)
    return r

  def loadPrompt(self, promptFile):
    promptFile = promptFile or 'openai.prompt'
    promptPath = (
        promptFile
        if os.path.isfile(promptFile)
        else os.path.join(self.prompts_dir, promptFile)
    )
    prompt = []
    if not os.path.isfile(promptPath):
      print('WARNING: Unable to locate OpenAI prompt file', promptFile)
    else:
      print('Using prompt file:', promptPath)
      with codecs.open(promptPath, encoding='utf-8') as f:
        prompt.append({'role': 'system', 'content': f.read().strip()})
    return prompt


if __name__ == '__main__':
  chat = OaiChat('cli')

  while True:
    try:
      s = input('> ')
    except KeyboardInterrupt:
      break
    if s:
      print(chat.respond(s).getText())
    else:
      break
  print('Closing GPT Server')