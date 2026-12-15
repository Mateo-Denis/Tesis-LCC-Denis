"""
Módulo de Lenguaje Natural Controlado (CNL) para formalización y realismo lingüístico.
Incluye el banco de átomos por dominios, oraciones de ruido, realizador y parser inverso.
"""

from __future__ import annotations
import re
from typing import Dict, List, Tuple, Optional
import logic_verifier as lv

# 12 dominios con al menos 40 átomos limpios cada uno
ATOM_BANK: Dict[str, List[str]] = {
    "chemistry": [
        "a chemical reaction occurs", "heat is released", "the temperature increases", "the pressure increases",
        "a gas is produced", "a precipitate forms", "the solution turns blue", "an acid is neutralized",
        "catalysts speed up the rate", "electrons transfer between atoms", "bonds break during the process",
        "new molecules are formed", "energy is absorbed from surroundings", "the pH level drops significantly",
        "toxic fumes escape the flask", "the mixture begins to boil", "metals oxidize rapidly in air",
        "crystals dissolve in water", "salts precipitate out of solution", "molecules vibrate with high frequency",
        "reactants deplete over time", "products accumulate in the vessel", "spectroscopy confirms the structure",
        "titration reaches the equivalence point", "isotopes decay at a steady rate", "flames turn a vibrant green",
        "viscosity increases with concentration", "polymers crosslink into a gel", "sublimation transforms the solid",
        "condensation coats the interior", "radicals initiate chain reactions", "hydration releases substantial warmth",
        "chromatography separates the pigments", "buffers maintain a stable acidity", "solubility reaches its maximum limit",
        "combustion consumes all oxygen", "valence electrons form stable pairs", "ionic compounds dissociate completely",
        "density changes across phases", "peroxides decompose upon heating"
    ],
    "cooking": [
        "the oven is preheated", "the dough rises properly", "the sauce simmers slowly", "salt enhances the flavor",
        "butter melts in the pan", "vegetables roast until tender", "the soup boils vigorously", "sugar caramelizes on heat",
        "meat rests before carving", "spices infuse the broth", "eggs whip into peaks", "flour thickens the gravy",
        "bread bakes a golden brown", "pasta cooks al dente", "oil reaches smoking point", "garlic browns too quickly",
        "pastry chills in refrigerator", "cheese melts over the dish", "herbs garnish the platter", "citrus zest brightens taste",
        "rice absorbs all liquid", "batter mixes without lumps", "frosting spreads smoothly", "water freezes into ice",
        "steaming cooks the fish", "charcoal smokes the ribs", "yeast ferments the mixture", "beans soak overnight",
        "nuts toast in the skillet", "cream whips into foam", "syrup reduces to a glaze", "trays cool on racks",
        "peppers roast on fire", "onions sweat in butter", "potatoes mash with cream", "apples bake in pastry",
        "custard sets in chill", "marinade tenderizes steak", "blender purees the fruit", "salad tosses with dressing"
    ],
    "traffic": [
        "the traffic light turns red", "cars stop at the intersection", "pedestrians cross the street", "speed limits are enforced",
        "congestion blocks the highway", "drivers wear their seatbelts", "buses arrive on schedule", "bicycles use the lane",
        "motorcycles weave through traffic", "accidents cause major delays", "police direct the vehicles", "horns honk in frustration",
        "potholes damage the tires", "bridges close for repairs", "tolls collect exact change", "headlights illuminate the road",
        "wipers clear the windshield", "pavement slickens with rain", "snowplows clear the snow", "signage indicates the exit",
        "roundabouts smooth the flow", "ambulances sound their sirens", "parking meters expire soon", "tow trucks clear wreckage",
        "freeways experience rush hour", "taxis pick up passengers", "subways transport commuters", "crosswalks protect walkers",
        "detours reroute the drivers", "gas stations sell fuel", "speed cameras flash offenders", "trucks carry heavy freight",
        "interchanges connect highways", "sidewalks crowd with people", "commuters wait for trains", "ferries cross the river",
        "guards operate the gates", "alarms sound in tunnels", "barriers block the path", "patrol cars monitor roads"
    ],
    "law": [
        "the contract is legally binding", "evidence proves the defendant guilty", "witnesses testify in court", "the jury reaches a verdict",
        "judges sentence the offender", "lawyers present their arguments", "appeals delay the execution", "settlements satisfy all parties",
        "patents protect intellectual property", "statutes limit liability claims", "testimony remains confidential", "warrants authorize the search",
        "bail secures temporary freedom", "subpoenas require mandatory attendance", "regulations govern corporate mergers", "trademark violations incur fines",
        "trustees manage estate assets", "plaintiffs file formal complaints", "defendants invoke their rights", "precedents guide legal rulings",
        "arbitration resolves the dispute", "probation monitors released convicts", "affidavits swear under oath", "injunctions halt the construction",
        "acquittals clear the accused", "convictions tarnish reputations", "prosecutors question the suspect", "charters establish organizational rules",
        "legislation passes houses", "vetos block the bill", "amendments modify the constitution", "proclamations declare holidays",
        "pardons release prisoners", "hearings examine public policy", "summons order court appearance", "litigation drags for years",
        "bylaws regulate local conduct", "counsel advises the client", "jurisdiction covers regional waters", "forfeitures seize illegal gains"
    ],
    "health": [
        "patients take prescribed medication", "doctors diagnose the illness", "nurses monitor vital signs", "vaccines prevent viral infections",
        "exercise strengthens cardiovascular endurance", "sleep restores cognitive function", "nutrients nourish the body", "surgeries correct anatomical flaws",
        "therapy improves mental well-being", "hospitals admit critical cases", "ambulances transport emergency patients", "pharmacies dispense healing drugs",
        "pathogens trigger immune responses", "antibodies neutralize foreign invaders", "metabolism converts food energy", "hydration prevents muscle cramps",
        "hypertension damages arterial walls", "inflammation causes joint swelling", "oncology departments treat tumors", "pediatricians examine young children",
        "dentists clean teeth regularly", "optometrists test visual acuity", "radiologists analyze x-ray scans", "cardiologists monitor heart rhythms",
        "epidemiologists track disease outbreaks", "physiotherapists rehabilitate injured joints", "psychiatrists prescribe psychiatric care", "dietitians plan balanced meals",
        "surgeons sterilize surgical tools", "laboratories test blood samples", "clinics offer preventive care", "insurance covers medical costs",
        "records track patient history", "treatments alleviate chronic pain", "recovery speeds up resting", "hygiene stops bacterial spread",
        "sanitation protects public health", "blood pressure normalizes slowly", "allergies trigger skin rashes", "vitamins boost immune systems"
    ],
    "school": [
        "students complete their homework", "teachers grade the exams", "principals enforce school rules", "libraries lend academic books",
        "classrooms feature interactive whiteboards", "auditoriums host morning assemblies", "cafeterias serve balanced lunches", "laboratories conduct science experiments",
        "gymnasiums host basketball games", "counselors advise college applicants", "buses transport students home", "textbooks explain complex concepts",
        "homework reinforces daily lessons", "lectures engage attentive listeners", "seminars promote critical debate", "research papers require citations",
        "grades reflect academic performance", "scholarships reward exceptional achievement", "enrollments increase each autumn", "graduations celebrate completed degrees",
        "recess allows outdoor play", "detentions punish rule breakers", "clubs foster extracurricular interests", "sports teams compete nationally",
        "band members practice instruments", "choirs sing harmonious melodies", "art studios display paintings", "computers assist digital learning",
        "quizzes test recent memory", "syllabi outline course expectations", "attendance records student presence", "honor rolls recognize excellence",
        "dean offices handle discipline", "alumni donate generous funds", "campuses plant leafy trees", "dormitories house resident students",
        "faculty meetings discuss policy", "trustees approve yearly budgets", "tutors help struggling learners", "fellowships fund doctoral research"
    ],
    "finance": [
        "investors diversify their portfolios", "stocks yield high dividends", "banks issue commercial loans", "inflation erodes purchasing power",
        "economies experience rapid growth", "budgets allocate funds wisely", "auditors examine financial records", "markets react to news",
        "taxes fund public infrastructure", "mortgages finance home purchases", "insurance mitigates unexpected risks", "cryptocurrencies fluctuate wildly",
        "corporations report quarterly earnings", "mergers create corporate giants", "bankruptcy liquidates remaining assets", "dividends reward loyal shareholders",
        "tariffs protect domestic industries", "subsidies support agricultural sectors", "pensions secure retirement income", "capital gains incur taxes",
        "interest rates rise steadily", "credit scores determine eligibility", "debit cards deduct funds instantly", "cashiers handle paper currency",
        "vaults secure physical gold", "receipts prove purchase transactions", "invoices bill clients promptly", "salaries compensate employees monthly",
        "bonuses reward exceptional productivity", "grants finance scientific research", "donations support charitable causes", "accounts accrue monthly interest",
        "statements summarize monthly spending", "exchanges trade foreign currencies", "brokers execute client orders", "hedge funds manage risk",
        "venture capitalists fund startups", "debt burdens strain budgets", "liquidity ensures financial stability", "tariffs restrict international trade"
    ],
    "software": [
        "compilers translate source code", "developers write clean code", "servers host web applications", "databases store relational data",
        "firewalls block malicious traffic", "algorithms solve complex problems", "frameworks accelerate software development", "tests verify system correctness",
        "debuggers isolate software bugs", "apis connect disparate services", "encryption protects sensitive data", "backups prevent data loss",
        "containers isolate runtime environments", "pipelines automate deployment processes", "repos track code history", "linters enforce style guides",
        "threads execute tasks concurrently", "processes manage system resources", "sockets establish network connections", "routers direct packet traffic",
        "protocols standardize communication rules", "caches speed up data retrieval", "logs record system events", "monitors track server health",
        "virtual machines emulate hardware", "interpreters execute scripts directly", "garbage collectors free memory", "pointers reference memory addresses",
        "arrays store sequential elements", "dictionaries map keys to values", "functions encapsulate reusable logic", "classes define object blueprints",
        "modules organize large codebases", "packages bundle related libraries", "releases deliver features publicly", "patches fix security flaws",
        "tokens authenticate user sessions", "sessions maintain user state", "cookies store client preferences", "dashboards display metric charts"
    ],
    "weather": [
        "meteorologists forecast rain showers", "hurricanes gather destructive force", "temperatures drop below freezing", "sunlight warms the earth",
        "clouds obscure the sun", "winds blow across plains", "thunderstorms produce loud lightning", "snowstorms blanket the mountains",
        "fog reduces highway visibility", "tornadoes destroy rural towns", "droughts parch agricultural fields", "floods submerge coastal roads",
        "humidity makes air heavy", "barometers measure atmospheric pressure", "rainbows appear after storms", "frost coats window glass",
        "hailstorms dent automobile roofs", "blizzards trap stranded travelers", "monsoons drench tropical regions", "typhoons strike island nations",
        "heatwaves strain power grids", "freezing rain glazes streets", "dew forms on grass blades", "gusts shake tall trees",
        "overcast skies block daylight", "stratus clouds blanket valleys", "cumulus clouds signal fair weather", "lightning strikes tall towers",
        "thunder rumbles in distance", "gales disrupt ferry services", "breezes cool the beach", "cold fronts move southward",
        "warm fronts bring moisture", "air masses collide violently", "satellites track storm tracks", "radars detect precipitation cells",
        "warnings alert local residents", "shelters protect vulnerable people", "umbrellas shield pedestrians", "sunglasses protect human eyes"
    ],
    "sports": [
        "athletes train every morning", "referees enforce game rules", "stadiums fill with fans", "teams win championship trophies",
        "coaches design winning plays", "players stretch before matches", "scoreboards display game clocks", "trophies reward victorious teams",
        "fans cheer from stands", "tournaments crown seasonal champions", "leagues schedule weekly games", "medals honor podium finishers",
        "swimmers race in pools", "runners sprint down tracks", "cyclists pedal up mountains", "boxers throw powerful punches",
        "golfers putt on greens", "skiers carve down slopes", "surfers ride ocean waves", "skaters glide on ice",
        "wrestlers grapple on mats", "gymnasts tumble on floors", "archers aim at targets", "shooters hit bullseyes",
        "sailors navigate choppy seas", "climbers scale steep cliffs", "divers plunge into water", "rowers synchronize their oars",
        "judges score the performance", "captains lead their squads", "substitutes enter the game", "managers oversee player trades",
        "scouts evaluate young talent", "physios treat sprained ankles", "fans wear team jerseys", "broadcasters commentate live action",
        "analysts review game tape", "owners finance stadium construction", "sponsors fund team uniforms", "supporter clubs organize rallies"
    ],
    "agriculture": [
        "farmers harvest ripe crops", "tractors plow the fields", "irrigation systems water plants", "fertilizers enrich soil nutrients",
        "pesticides eliminate harmful insects", "greenhouses protect tender seedlings", "barns store harvested grain", "orchards produce juicy apples",
        "vineyards cultivate wine grapes", "apiaries produce sweet honey", "pastures graze dairy cows", "shepherds tend grazing flocks",
        "seeds germinate in soil", "roots absorb underground moisture", "stems grow toward sunlight", "leaves photosynthesize solar energy",
        "flowers bloom in spring", "pollinators transfer pollen grains", "weeds choke crop growth", "pruning encourages healthy branches",
        "compost recycles organic waste", "silos store winter feed", "plows turn over earth", "harrows smooth seedbeds",
        "combines thresh wheat kernels", "balers compress hay bales", "milkers extract fresh milk", "sheers clip wool fleeces",
        "incubators hatch baby chicks", "vets vaccinate farm livestock", "fences keep livestock contained", "barnyards house farm animals",
        "wells supply fresh water", "windmills pump groundwater", "sheds store farming tools", "markets sell fresh produce",
        "cooperatives distribute local harvest", "agronomists test soil samples", "botanists study plant diseases", "horticulturists graft fruit trees"
    ],
    "transport": [
        "airplanes take off smoothly", "trains depart from platforms", "ships sail across oceans", "subways transport daily commuters",
        "helicopters land on pads", "elevators lift passengers upward", "escalators move crowds between floors", "cranes lift heavy cargo",
        "forklifts stack warehouse pallets", "ambulances rush to emergencies", "firetrucks respond to alarms", "police cruisers patrol streets",
        "passengers board the aircraft", "conductors check railway tickets", "captains navigate shipping lanes", "pilots monitor cockpit instruments",
        "mechanics service airplane engines", "dockworkers unload cargo ships", "dispatchers coordinate fleet routes", "stationmasters signal train departures",
        "runways guide landing planes", "rails anchor steel trains", "harbors shelter anchored boats", "terminals process departing travelers",
        "luggage carts carry bags", "security checkpoints screen passengers", "customs agents inspect passports", "tickets grant travel access",
        "schedules list departure times", "maps guide lost drivers", "compasses indicate true north", "GPS devices track locations",
        "speedometers measure vehicle velocity", "odometers record total mileage", "fuel gauges show gas levels", "mirrors eliminate blind spots",
        "seatbelts secure seated passengers", "airbags deploy during crashes", "bumpers absorb low impacts", "headlights pierce dark nights"
    ]
}

# 60 oraciones de ruido neutras y limpias
NOISE_BANK: List[str] = [
    "the weather is quite pleasant today", "several people walked past the open window",
    "a distant clock struck the top of the hour", "birds chirped loudly in the nearby trees",
    "the old wooden floorboards creaked softly", "dust particles danced in the streaming sunlight",
    "a gentle breeze ruffled the curtains", "someone left a coffee cup on the wooden table",
    "the office printer hummed quietly in the corner", "a car alarm echoed from down the street",
    "soft classical music played on the radio", "the wall clock ticked in a steady rhythm",
    "fresh flowers stood in a glass vase", "newspapers lay scattered across the lounge chair",
    "the fluorescent lights flickered once", "a pigeon landed briefly on the balcony railing",
    "the hallway was painted a neutral shade of gray", "papers rustled inside a nearby briefcase",
    "an envelope arrived in the morning mail", "the telephone rang twice before stopping",
    "shadows lengthened across the courtyard", "a stray cat wandered across the lawn",
    "the coffee machine began to brew a fresh pot", "books were neatly stacked on the bookshelf",
    "the wooden door stood slightly ajar", "clouds drifted lazily across the sky",
    "a bicycle leaned against the brick wall", "keys jingled inside a leather pocket",
    "the room smelled faintly of lavender", "a pair of glasses rested on the desk",
    "the staircase was made of polished stone", "an old painting hung on the east wall",
    "ceramic tiles covered the kitchen floor", "a glass of water sat on the nightstand",
    "the curtains blocked out the harsh glare", "a notebook lay open to a blank page",
    "footsteps echoed down the empty corridor", "the elevator arrived with a soft chime",
    "a calendar marked the end of the month", "metal filing cabinets lined the back wall",
    "the desk lamp cast a warm amber glow", "a ceramic mug rested on a coaster",
    "posters adorned the bulletin board", "the window latch clicked securely into place",
    "a leather armchair faced the fireplace", "rugs softened the acoustics of the room",
    "the ceiling fan spun at a low speed", "blueprints were rolled up on the drafting table",
    "a wristwatch ticked silently on the wrist", "the front gate creaked in the wind",
    "storage boxes filled the upper shelf", "a woolen scarf hung from the coat hook",
    "the water fountain bubbled in the foyer", "recycling bins sat by the back exit",
    "a bulletin board listed weekly announcements", "the television screen displayed a screensaver",
    "ambient chatter filled the shared lobby", "a leather-bound ledger lay on the counter",
    "the brass doorknob felt cold to the touch", "a cardboard box blocked the doorway"
]

FORBIDDEN_WORDS = {
    'if', 'then', 'and', 'or', 'not', 'no', 'never', 'both', 'either', 'neither', 'nor',
    'unless', 'only', 'whether', 'but', 'otherwise', 'therefore', 'hence', 'thus',
    'because', 'when', 'if and only if', 'it is not the case that'
}

def is_clean_atom(s: str) -> bool:
    s_low = s.lower().strip()
    if not (3 <= len(s_low.split()) <= 12):
        return False
    if any(p in s_low for p in [',', ';', ':', '(', ')', '[', ']', '{', '}']):
        return False
    tokens = re.findall(r'\b[a-z\']+\b', s_low)
    if any(f in tokens for f in FORBIDDEN_WORDS):
        return False
    if s_low.endswith("n't") or any(t.endswith("n't") for t in tokens):
        return False
    if any(w in tokens for w in ['not', 'no', 'never', 'neither', 'nor']):
        return False
    return True

# Validación estricta del banco al importar el módulo
for dom, atoms in ATOM_BANK.items():
    for atom in atoms:
        if not is_clean_atom(atom):
            raise AssertionError(f"Átomo sucio detectado en dominio '{dom}': '{atom}'")

for noise in NOISE_BANK:
    if not is_clean_atom(noise):
        raise AssertionError(f"Oración de ruido sucia detectada: '{noise}'")


class CNLError(Exception):
    pass


def realize(ast: Tuple, symbols: Dict[str, str], variant: int = 0) -> str:
    nt = ast[0]
    if nt == 'var':
        v = ast[1]
        if v not in symbols:
            raise CNLError(f"Símbolo no declarado para variable '{v}'")
        return symbols[v]
    elif nt == 'bot':
        return "falsehood"
    elif nt == 'not':
        sub = realize(ast[1], symbols, variant)
        return f"it is not the case that {sub}"
    elif nt == 'and':
        left = realize(ast[1], symbols, variant)
        right = realize(ast[2], symbols, variant)
        return f"both {left} and {right}"
    elif nt == 'or':
        left = realize(ast[1], symbols, variant)
        right = realize(ast[2], symbols, variant)
        return f"either {left} or {right} (or both)"
    elif nt == 'imp':
        left = realize(ast[1], symbols, variant)
        right = realize(ast[2], symbols, variant)
        if variant == 1 and ast[1][0] != 'imp':
            return f"{right} whenever {left}"
        return f"if {left}, then {right}"
    elif nt == 'iff':
        left = realize(ast[1], symbols, variant)
        right = realize(ast[2], symbols, variant)
        return f"{left} if and only if {right}"
    else:
        raise CNLError(f"Nodo AST desconocido: {nt}")


def parse_cnl(text: str, symbols: Dict[str, str]) -> Tuple:
    t_clean = text.strip().lower()
    inv_symbols = {v.lower(): k for k, v in symbols.items() if v}

    def match_atom(s: str) -> Optional[Tuple]:
        s_clean = s.strip()
        if s_clean in inv_symbols:
            return ('var', inv_symbols[s_clean])
        return None

    if t_clean == "falsehood":
        return ('bot',)

    direct_atom = match_atom(t_clean)
    if direct_atom:
        return direct_atom

    if t_clean.startswith("it is not the case that "):
        sub_text = t_clean[len("it is not the case that "):].strip()
        return ('not', parse_cnl(sub_text, symbols))

    if t_clean.startswith("both ") and " and " in t_clean:
        body = t_clean[5:]
        parts = split_top_level(body, " and ")
        if len(parts) == 2:
            return ('and', parse_cnl(parts[0], symbols), parse_cnl(parts[1], symbols))

    if t_clean.startswith("either ") and " or " in t_clean:
        body = t_clean[7:]
        body_clean = re.sub(r'\s*\(or both\)\s*$', '', body)
        parts = split_top_level(body_clean, " or ")
        if len(parts) == 2:
            return ('or', parse_cnl(parts[0], symbols), parse_cnl(parts[1], symbols))

    if t_clean.startswith("if ") and ", then " in t_clean:
        body = t_clean[3:]
        parts = split_top_level(body, ", then ")
        if len(parts) == 2:
            return ('imp', parse_cnl(parts[0], symbols), parse_cnl(parts[1], symbols))

    if " if and only if " in t_clean:
        parts = split_top_level(t_clean, " if and only if ")
        if len(parts) == 2:
            return ('iff', parse_cnl(parts[0], symbols), parse_cnl(parts[1], symbols))

    raise CNLError(f"No se pudo parsear la oración CNL: '{text}'")


def split_top_level(s: str, sep: str) -> List[str]:
    # Particionado auxiliar seguro para conectivas principales
    idx = s.find(sep)
    if idx == -1:
        return [s]
    return [s[:idx], s[idx+len(sep):]]


def assemble_text(premises_nl: List[str], conclusion_nl: str, rng, n_noise: int) -> str:
    sentences = [p.capitalize() + "." for p in premises_nl]
    if n_noise > 0 and NOISE_BANK:
        chosen_noise = rng.sample(NOISE_BANK, min(n_noise, len(NOISE_BANK)))
        for noise in chosen_noise:
            pos = rng.randint(0, len(sentences))
            sentences.insert(pos, noise.capitalize() + ".")
    
    concl_intro = rng.choice(["Therefore", "Hence", "Thus", "It follows that"])
    conclusion_sentence = f"{concl_intro}, {conclusion_nl}."
    sentences.append(conclusion_sentence)
    return " ".join(sentences)