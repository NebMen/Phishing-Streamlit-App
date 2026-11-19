"""
URL Feature Extractor for Phishing Detection
Extracts the 30 structural, lexical, and network features required by the trained models.
Pure Python standard library + requests (no external DNS or WHOIS packages required).
"""

import re
import socket
import time
from urllib.parse import urlparse
import pandas as pd
import requests

# Exact feature column names in the exact order expected by the trained models
MODEL_COLUMNS = [
    'qty_dot_url',
    'qty_hyphen_url',
    'qty_slash_url',
    'qty_equal_url',
    'qty_and_url',
    'qty_percent_url',
    'length_url',
    'qty_dot_domain',
    'qty_vowels_domain',
    'domain_length',
    'qty_hyphen_directory',
    'qty_slash_directory',
    'qty_percent_directory',
    'directory_length',
    'qty_percent_file',
    'file_length',
    'qty_dot_params',
    'qty_equal_params',
    'qty_and_params',
    'qty_percent_params',
    'params_length',
    'qty_params',
    'time_response',
    'asn_ip',
    'time_domain_activation',
    'time_domain_expiration',
    'qty_ip_resolved',
    'qty_nameservers',
    'qty_mx_servers',
    'ttl_hostname',
]

VOWELS = set('aeiouAEIOU')


def extract_lexical_features(raw_url: str):
  """Extracts the 22 syntactic/lexical features from the URL string (< 1 millisecond).

  According to the dataset standard, the protocol (http://, https://) is
  stripped
  before computing character counts and lengths.
  """
  url_str = raw_url.strip()

  # 1. Strip protocol (http://, https://, ftp://) if present
  url_stripped = re.sub(r'^[a-zA-Z]+://', '', url_str)

  # 2. Parse using urlparse (prepend http:// for reliable netloc/path parsing)
  parsed = urlparse('http://' + url_stripped)

  # Domain (hostname without port)
  domain = (parsed.netloc or '').split(':')[0]

  # Directory is the full path
  path = parsed.path or ''
  directory = path

  # File is the terminal segment if path does not end with /
  file = path.rsplit('/', 1)[-1] if (path and not path.endswith('/')) else ''

  # Query parameters (including the leading '?')
  query = parsed.query or ''
  params = ('?' + query) if query else ''
  qty_params = len([p for p in query.split('&') if p]) if query else 0

  # Count vowels in domain
  qty_vowels_domain = sum(1 for c in domain if c in VOWELS)

  features = {
      'qty_dot_url': url_stripped.count('.'),
      'qty_hyphen_url': url_stripped.count('-'),
      'qty_slash_url': url_stripped.count('/'),
      'qty_equal_url': url_stripped.count('='),
      'qty_and_url': url_stripped.count('&'),
      'qty_percent_url': url_stripped.count('%'),
      'length_url': len(url_stripped),
      'qty_dot_domain': domain.count('.'),
      'qty_vowels_domain': qty_vowels_domain,
      'domain_length': len(domain),
      'qty_hyphen_directory': directory.count('-'),
      'qty_slash_directory': directory.count('/'),
      'qty_percent_directory': directory.count('%'),
      'directory_length': len(directory),
      'qty_percent_file': file.count('%'),
      'file_length': len(file),
      'qty_dot_params': params.count('.'),
      'qty_equal_params': params.count('='),
      'qty_and_params': params.count('&'),
      'qty_percent_params': params.count('%'),
      'params_length': len(params),
      'qty_params': qty_params,
  }

  return {
      'url_stripped': url_stripped,
      'domain': domain,
      'directory': directory,
      'file': file,
      'params': params,
      'features': features,
  }


def extract_network_features(domain: str, fetch_live: bool = False):
  """Extracts live network/host features (IP resolution, HTTP latency).

  Falls back safely to 0s (matching the dataset preprocessing where missing
  values = 0).
  """
  net = {
      'time_response': 0.0,
      'asn_ip': 0,
      'time_domain_activation': 0,
      'time_domain_expiration': 0,
      'qty_ip_resolved': 0,
      'qty_nameservers': 0,
      'qty_mx_servers': 0,
      'ttl_hostname': 0,
  }
  diagnostics = {
      'resolved_ips': [],
      'is_reachable': False,
      'latency_ms': None,
  }

  if not fetch_live or not domain:
    return net, diagnostics

  # 1. Resolve IP addresses via Python standard library socket
  try:
    _, _, ips = socket.gethostbyname_ex(domain)
    net['qty_ip_resolved'] = len(ips)
    diagnostics['resolved_ips'] = ips
    if ips:
      diagnostics['is_reachable'] = True
  except Exception:
    pass

  # 2. HTTP response time (with strict 1.5s timeout)
  try:
    res = requests.get(
        f'https://{domain}',
        timeout=1.5,
        headers={'User-Agent': 'Mozilla/5.0'},
    )
    net['time_response'] = round(res.elapsed.total_seconds(), 6)
    diagnostics['latency_ms'] = round(res.elapsed.total_seconds() * 1000, 1)
    diagnostics['is_reachable'] = True
  except Exception:
    try:
      res = requests.get(
          f'http://{domain}',
          timeout=1.5,
          headers={'User-Agent': 'Mozilla/5.0'},
      )
      net['time_response'] = round(res.elapsed.total_seconds(), 6)
      diagnostics['latency_ms'] = round(res.elapsed.total_seconds() * 1000, 1)
      diagnostics['is_reachable'] = True
    except Exception:
      net['time_response'] = 0.0

  return net, diagnostics


def parse_url_to_dataframe(
    raw_url: str, fetch_live: bool = False
) -> pd.DataFrame:
  """Main entry point: Parses a single raw URL string into a pandas DataFrame

  containing the exact 30 features ready for model prediction.
  """
  lex = extract_lexical_features(raw_url)
  net, _ = extract_network_features(lex['domain'], fetch_live=fetch_live)

  combined = {**lex['features'], **net}
  return pd.DataFrame([combined])[MODEL_COLUMNS]


def parse_url_details(raw_url: str, fetch_live: bool = False):
  """Returns the DataFrame, extracted component info, and diagnostic metrics."""
  lex = extract_lexical_features(raw_url)
  net, diagnostics = extract_network_features(
      lex['domain'], fetch_live=fetch_live
  )

  combined = {**lex['features'], **net}
  df = pd.DataFrame([combined])[MODEL_COLUMNS]

  components = {
      'Raw URL': raw_url,
      'Stripped URL': lex['url_stripped'],
      'Domain': lex['domain'],
      'Directory': lex['directory'] if lex['directory'] else '(none)',
      'File': lex['file'] if lex['file'] else '(none)',
      'Parameters': lex['params'] if lex['params'] else '(none)',
      'Resolved IPs': (
          ', '.join(diagnostics['resolved_ips'])
          if diagnostics['resolved_ips']
          else ('Lookup skipped' if not fetch_live else 'None / Unresolved')
      ),
      'Response Latency': (
          f"{diagnostics['latency_ms']} ms"
          if diagnostics['latency_ms'] is not None
          else ('Lookup skipped' if not fetch_live else 'Unreachable / Timeout')
      ),
  }

  return df, components, diagnostics
