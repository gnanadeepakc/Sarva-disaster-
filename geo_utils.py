# geo_utils.py

import spacy
import ssl
import certifi
from geopy.geocoders import Nominatim

nlp = spacy.load("en_core_web_sm")

# Windows fix: ssl_context with certifi works on Windows too,
# but Nominatim on Windows sometimes ignores the ssl_context kwarg.
# We set the default SSL context globally instead.
ssl._create_default_https_context = ssl.create_default_context
geolocator = Nominatim(user_agent="sihndrf-bot", timeout=10)

def extract_location(text):
    doc = nlp(text)
    for ent in doc.ents:
        if ent.label_ in ("GPE", "LOC"):
            try:
                location = geolocator.geocode(ent.text)
                if location and "India" in location.address:
                    parts = [p.strip() for p in location.address.split(",")]
                    state = parts[-2] if len(parts) >= 2 else None
                    return {
                        "raw_text": ent.text,
                        "latitude": location.latitude,
                        "longitude": location.longitude,
                        "state": state,
                        "full_address": location.address
                    }
            except Exception as e:
                print(f"Location error: {e}")
    return None
