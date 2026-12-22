import json
import random
import re

random.seed(43)

names = set(['Baiter Park', 'Old Mill House', 'Al Matammah District (Sudan)', 'ETAP 26s', 'Electrolyte–insulator–semiconductor sensor', 'Library Foundation Hatta', 'Koh Rong', 'Krini, Patras', 'Neil Marcus', "2021 World Single Distances Speed Skating Championships – Women's team pursuit", '2022 Kansas Jayhawks football team', 'Konrad Frühwald (politician, born 1890)', 'Katvari Manor', 'JetForm', 'Play (UK magazine)', 'Dániel Horváth', 'Nada personal (1996 TV series)', 'Irish Folklore Commission', 'Hasarius cheliceroides', 'Māris Gulbis', 'Scottish Gaelic phonology and orthography', 'Lea Riders Group', 'Abrek Zaur', 'Chester Francis Cobb', 'Jiggs and Maggie (film series)', 'Murray Foster', 'Monastery of El Paular', 'Terry Stephens (footballer)', 'Brewton, Alabama', 'Lead Upturn 2009: Summer Day & Night Fever', 'Faded Seaside Glamour', "Knightswood St Margaret's Pwarish Church", 'Merle Kodo Boyd', 'Tōshōin', 'Lotfi Abdelli', 'Kalhur, East Azerbaijan', 'Closure Commemoration Medal', 'St. Thomas University (Florida)', 'Pressure (Billy Joel song)', '2nd Division (Imperial Japanese Army)', 'Al-Muntada al-Adabi', 'Maciej Śliwowski', 'Franciscus Portus', 'The Roaring West', "Nevada's 19th Senate district", 'Adolph E. Waller', 'Hinduism and Sikhism', 'Judge Kimball', 'Oregon State Penitentiary', 'NHL entry draft', 'Toh Guan MRT station', 'Tranquille River', 'Tsutsui Sadatsugu', 'Jacksonville Jewish Center', 'Sau Sakhi', 'Costabona', 'Mier Wolf House', 'Petronila Gaú', 'Sea lion (disambiguation)', 'Karjalan Rugby Joensuu', 'VinylDisc', 'Gwarighat', 'Kosrae State Department of Education', 'Shōfuku-ji (Higashimurayama)', 'NWA United States Tag Team Championship (Lightning One version)', 'Tuamarina', '2017 International Tennis Tournament of Cortina', 'James Ryan (cricketer)', 'Léonard Pétion Laroche', 'Ahmet Yakupoğlu', 'Star Traders: Frontiers', '1968 NCAA University Division football season', 'Amir Khan (Tonk State)', 'Donato Mancini', 'Alain Claeys', 'Aedes triseriatus', 'Statistics of the COVID-19 pandemic in Pakistan', '2015 Turkmenistan First League', 'Susan Irvine', 'Get a Job (song)', 'Daniel Islas', 'Jackie McKeever', 'Kruholets', 'Mr. Wonderful (1955 song)', 'Boșorog', 'Ministry of Health and Social Affairs (Sweden)', 'Bateman, Western Australia', 'List of 20th Century Fox films (2000–2020)', 'Amenia (town), New York', 'Elizabeth W. Greenwood', 'Coheelee Creek Covered Bridge', 'Murexsul zonatus', '2015–16 South of Scotland Football League', 'Alexander MacGregor Stephen', '2017 PKNS F.C. season', 'Shell UK Ltd v Lostock Garages Ltd', 'William Watts Ball', 'Avery Cardoza', 'Joe Reihsen', 'Dominican Republic at the 1984 Summer Olympics', 'Ekuku', '2003 V8 Supercar season', 'Kupiainen', 'Donnie Neuenberger', 'Earth, Wind & Fire: Live', 'Bruchköbel', 'Sobrado halt', '× Laeliocatonia', 'Vancroft', 'Fasciculus lateralis', 'Guwahati Refinery', 'José Raymundo Del Río', 'Sherry Chayat', 'Ilinca Manolache', 'Maria Vitória (film)', 'Champagnier', 'Palenque railway station (Tren Maya)', 'Turun Weikot', 'Jerry Tollbring', 'Millionaires tax (Washington state)', 'Jepson Art Institute', 'Sthenopis thule', 'John Somerville, 4th Lord Somerville', 'Elliott Kastner', 'Gillian Zinser', 'Howard Bailey (baseball)', 'Campodea grassii', 'Apu, Azerbaijan', 'Ryōtarō', 'Island Beskids', 'LWMA', 'Allan Clarke (rugby union)', 'Lakhtar railway station', 'Burleigh Brae and Webster Boathouse', 'Olympic Cereal Mill', 'Roberto Zywica', 'Linda Konttorp', 'Mexican Legion of Honor', 'Titanites', 'Karsiborska Kępa', 'Abbotsley', 'Jack Clemons', 'National Lacrosse League Defensive Player of the Year Award', 'O Friend, This Waiting!', 'Silvat', 'Ove Høegh-Guldberg', 'Ronald Gerrard', 'JLG Architects', 'Navour-sur-Grosne', 'Leites Nestlé'])
candidates = {n: [] for n in names}

for i in range(1, 43):
    print(f"file: {i}")
    with open(f"chunks/output_{i}.jsonl", "r", encoding="utf-8") as f:
        for line_no, raw in enumerate(f):
            data = json.loads(raw)
            name = data.get("article_name", "").strip()
            if name in names:
                candidates[name].append((i, line_no, data.get("chunk", "").strip()))

def is_good(text):
    words = text.split()
    if len(words) < 200:
        return False
    digit_words = sum(1 for w in words if re.search(r"\d", w))
    return digit_words / len(words) < 0.25

def bad_title(name):
    n = name.lower()
    return n.startswith("list of") or "disambiguation" in n

def main_2():
    picked = []
    for name, chunks in candidates.items():
        if bad_title(name):
            continue
        good = [c for c in chunks if is_good(c[2])]
        if len(chunks) < 3 or not good:           # skip stubs / nothing usable
            continue
        file_no, line_no, text = random.choice(good)
        picked.append({"article": name, "file": file_no, "line": line_no, "chunk": text})

    print(f"kept {len(picked)} of {len(names)} articles")
    with open("eval_candidates.json", "w", encoding="utf-8") as f:
        json.dump(picked, f, indent=1, ensure_ascii=False)