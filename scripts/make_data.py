"""Seeded synthetic filename-classification dataset generator.

Generates data/train.csv and data/val.csv with 14 labels matching slm/nn.py
and the Downloads Folder Organizer specification.
"""

from __future__ import annotations

import argparse
import csv
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

LABELS = [
    "Acads/",
    "Books/",
    "Notes/",
    "Reports/",
    "Invoices/",
    "Resumes/",
    "Certificates/",
    "Datasets/",
    "Code/",
    "Installers/",
    "Movies/",
    "Songs/",
    "Screenshots/",
    "Misc/",
]

TARGET_COUNTS = {
    "Acads/": 1500,
    "Books/": 1000,
    "Notes/": 1000,
    "Reports/": 1000,
    "Invoices/": 1000,
    "Resumes/": 1000,
    "Certificates/": 1000,
    "Datasets/": 1000,
    "Code/": 500,
    "Installers/": 500,
    "Movies/": 1000,
    "Songs/": 1000,
    "Screenshots/": 1000,
    "Misc/": 2000,
}

# --- Shared vocabularies ---
YEARS = [str(y) for y in range(2016, 2027)]
MONTHS_SHORT = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
MONTHS_NUM = [f"{m:02d}" for m in range(1, 13)]
QUARTERS = ["Q1", "Q2", "Q3", "Q4"]

FIRST_NAMES = [
    "Aarav", "Priya", "Rohan", "Ananya", "Vikram", "Neha", "Kabir", "Meera",
    "Lucas", "Elena", "Marcus", "Sofia", "Daniel", "Hannah", "Omar", "Zara",
    "Kenji", "Yuki", "Mateo", "Camila", "Liam", "Nadia", "Noah", "Chloe",
    "Arjun", "Kavya", "Dev", "Ishaan", "Sana", "Tariq", "Claire", "Henrik",
]
LAST_NAMES = [
    "Sharma", "Patel", "Mehta", "Nair", "Kulkarni", "Verma", "Rao", "Iyer",
    "Muller", "Schmidt", "Garcia", "Lopez", "Kim", "Park", "Tanaka", "Sato",
    "Chen", "Wang", "Smith", "Johnson", "Brown", "Taylor", "Dubois", "Moreau",
    "Rossi", "Conti", "Ali", "Hassan", "Novak", "Kowalski", "Silva", "Costa",
]

COMPANIES = [
    "Stripe", "AWS", "Cloudflare", "Vercel", "Datadog", "Snowflake", "Figma",
    "Notion", "Atlassian", "Linear", "DigitalOcean", "Hetzner", "Twilio",
    "Razorpay", "Zerodha", "Swiggy", "Zomato", "Flipkart", "Uber", "Airbnb",
    "Spotify", "Adobe", "Microsoft", "Google", "Oracle", "SAP", "Siemens",
    "Bosch", "Philips", "Vodafone", "Airtel", "Jio", "Deloitte", "KPMG",
]

VENUES = [
    "NeurIPS", "ICML", "ICLR", "CVPR", "ACL", "EMNLP", "AAAI", "KDD",
    "SIGMOD", "VLDB", "OSDI", "SOSP", "CHI", "WWW", "ECCV", "NAACL",
    "IEEE", "ACM", "arXiv", "Nature", "Science", "JMLR", "TMLR",
]

RESEARCH_TOPICS = [
    "Attention_Mechanisms", "Graph_Neural_Networks", "Diffusion_Models",
    "Sparse_Autoencoders", "Federated_Learning", "Causal_Inference",
    "Reinforcement_Learning", "Zero_Shot_Retrieval", "Quantized_Transformers",
    "Contrastive_Pretraining", "Bayesian_Optimization", "Neural_ODEs",
    "Multimodal_Alignment", "Low_Rank_Adaptation", "Token_Pruning",
    "State_Space_Models", "Mechanistic_Interpretability", "Active_Learning",
    "Differential_Privacy", "Program_Synthesis", "Tabular_Foundation_Models",
    "Protein_Folding", "Climate_Downscaling", "Speech_Diarization",
    "Compiler_Autotuning", "Distributed_Consensus", "Stream_Processing",
]

BOOK_TITLES = [
    "Designing_Data_Intensive_Applications", "Deep_Learning_Foundations",
    "Introduction_to_Algorithms", "Operating_Systems_Three_Easy_Pieces",
    "Compilers_Principles_Techniques", "Linear_Algebra_Done_Right",
    "Statistical_Rethinking", "Pattern_Recognition_and_Machine_Learning",
    "Clean_Architecture", "The_Pragmatic_Programmer", "Fluent_Python",
    "Database_Internals", "Computer_Networking_Top_Down", "Modern_Control_Theory",
    "Quantum_Computing_for_Everyone", "Organic_Chemistry_Essentials",
    "Macroeconomics_Theory_and_Policy", "Behavioral_Economics_Handbook",
    "Elements_of_Information_Theory", "Convex_Optimization",
    "Discrete_Mathematics_and_Applications", "Software_Engineering_at_Google",
    "Crafting_Interpreters", "Hands_On_Systems_Programming",
]

PUBLISHERS = ["OReilly", "MIT_Press", "Pearson", "Springer", "Manning", "NoStarch", "Cambridge", "Packt", "Wiley", "Penguin"]

COURSES = [
    "CS101", "CS202", "CS301", "CS410", "CS505", "EE201", "EE312", "MA102",
    "MA204", "PH101", "CH103", "EC210", "BIO115", "STAT301", "ML402", "DB305",
    "OS310", "NET220", "AI450", "SEC330",
]
STUDY_TOPICS = [
    "Dynamic_Programming", "Graph_Traversal", "Shortest_Paths", "B_Trees",
    "Query_Optimization", "Virtual_Memory", "Process_Scheduling", "TCP_Congestion",
    "Eigenvalues", "Fourier_Transforms", "Thermodynamics", "Electromagnetism",
    "Backpropagation", "Gradient_Descent", "Regularization", "Hypothesis_Testing",
    "Relational_Algebra", "Concurrency_Control", "Deadlock_Detection", "RSA_Crypto",
    "Supply_and_Demand", "Cell_Signaling", "Linear_Regression", "SVM_Kernels",
]

REPORT_SUBJECTS = [
    "Quarterly_Revenue", "System_Reliability", "Incident_Postmortem",
    "Security_Audit", "User_Retention", "Cloud_Spend", "Market_Expansion",
    "Product_Launch", "Supply_Chain", "ESG_Compliance", "Customer_Churn",
    "Latency_Benchmark", "A_B_Test_Analysis", "Annual_Performance",
    "Risk_Assessment", "Vendor_Evaluation", "Infrastructure_Migration",
    "Hiring_Pipeline", "Budget_Forecast", "Accessibility_Review",
]

INVOICE_ITEMS = [
    "Cloud_Hosting", "API_Usage", "Software_License", "Consulting_Fee",
    "Domain_Renewal", "Electricity_Bill", "Broadband_Internet", "Mobile_Plan",
    "Flight_Booking", "Hotel_Stay", "Equipment_Purchase", "Maintenance_Plan",
    "Subscription_Renewal", "Freight_Shipping", "Office_Supplies", "Water_Utility",
]

ROLES = [
    "Software_Engineer", "ML_Engineer", "Data_Scientist", "Backend_Developer",
    "Frontend_Engineer", "DevOps_Engineer", "Product_Manager", "UX_Designer",
    "Quantitative_Analyst", "Security_Analyst", "Systems_Architect", "QA_Engineer",
    "FullStack_Developer", "Research_Intern", "Data_Engineer",
]

CERT_TYPES = [
    "Course_Completion", "AWS_Solutions_Architect", "Kubernetes_Admin",
    "First_Aid_Training", "Degree_Provisional", "Transcript_Official",
    "Birth_Certificate", "Tax_Residency", "Vaccination_Record",
    "Flight_E_Ticket", "Train_Boarding_Pass", "Concert_Entry_Pass",
    "Event_Badge", "Hackathon_Winner", "Internship_Certificate",
    "Driving_License_Copy", "National_ID_Card", "Passport_Scan_ID",
]

DATASET_DOMAINS = [
    "nyc_taxi_trips", "ecommerce_orders", "weather_stations", "stock_ohlcv",
    "housing_prices", "customer_churn", "credit_fraud", "flight_delays",
    "covid_cases", "air_quality_index", "movie_ratings", "energy_consumption",
    "clickstream_events", "iot_sensor_logs", "retail_inventory", "nlp_sentiment",
    "protein_sequences", "satellite_landcover", "telecom_calls", "hr_attrition",
    "bike_sharing", "food_delivery_times", "hospital_readmissions", "bank_loans",
]

CODE_MODULES = [
    "auth_middleware", "rate_limiter", "db_pool", "cache_manager", "worker_queue",
    "cli_parser", "metrics_exporter", "schema_migrator", "webhook_handler",
    "token_validator", "search_index", "file_watcher", "retry_policy",
    "config_loader", "batch_processor", "graph_solver", "http_client",
    "logger_setup", "embedding_store", "serializer",
]

INSTALLER_APPS = [
    "VSCode", "DockerDesktop", "NodeJS", "Python", "Git", "PostgreSQL",
    "Obsidian", "Firefox", "VLC", "7Zip", "Blender", "Audacity", "Postman",
    "Slack", "Zoom", "Discord", "Notion", "WinRAR", "GIMP", "Inkscape",
    "VirtualBox", "Steam", "OBS_Studio", "Tailscale", "WireGuard",
]

MOVIE_WORDS_A = [
    "Midnight", "Silent", "Crimson", "Broken", "Last", "Hidden", "Eternal",
    "Neon", "Lost", "Frozen", "Golden", "Shadow", "Iron", "Glass", "Velvet",
    "Distant", "Wild", "Dark", "Bright", "Final", "Secret", "Parallel",
]
MOVIE_WORDS_B = [
    "Horizon", "Harbor", "Echo", "Protocol", "Empire", "Voyage", "Winter",
    "Canyon", "Mirage", "Signal", "Legacy", "Labyrinth", "Frontier", "Dawn",
    "Pulse", "Chronicle", "Kingdom", "Passage", "Drift", "Eclipse", "Valley",
]
VIDEO_TAGS = ["1080p", "720p", "2160p_4K", "BluRay", "WEBRip", "WEB-DL", "x264", "x265_HEVC", "HDR10"]

ARTISTS = [
    "Arctic_Echoes", "Velvet_Pulse", "Nora_Vane", "Kaito_Beats", "Solstice",
    "Midnight_Transit", "Clara_Sands", "Rohan_K", "Neon_Harbor", "Lunar_Drift",
    "The_Paper_Kites", "Glass_Tides", "Aarav_Live", "Sora_Project", "Echo_Chamber",
    "Silver_Lining", "Dusty_Vinyl", "Blue_Note_Trio", "Canyon_Sun", "Static_Bloom",
]
SONG_TITLES = [
    "Rain_on_Glass", "Paper_Planes", "Midnight_Drive", "Golden_Hour", "Lost_in_Static",
    "City_Lights", "Ocean_Breeze", "Broken_Clock", "Neon_Dreams", "Fading_Embers",
    "Slow_Motion", "Echoes_of_You", "Summer_Haze", "Velvet_Sky", "Afterglow",
    "Gravity_Falls", "Distant_Thunder", "Starlight_Waltz", "Empty_Streets", "Runaway",
    "Heartbeat", "Solitude", "Horizon_Line", "Winter_Song",
]

SCREENSHOT_APPS = [
    "Chrome", "VSCode", "Terminal", "Figma", "Slack", "Notion", "Dashboard",
    "Settings", "Error_Dialog", "Billing_Page", "Analytics", "GitHub_PR",
    "Zoom_Call", "Excel_Sheet", "PDF_Viewer", "Calendar", "Login_Screen",
]

TYPO_MAP = {
    "invoice": ["invocie", "invoce", "invoic"],
    "report": ["repot", "reprot", "rport"],
    "resume": ["resme", "resum", "reusme"],
    "certificate": ["certifcate", "certficate", "certif"],
    "assignment": ["assigment", "assignmnt", "asgn"],
    "lecture": ["lectre", "lectur", "lec"],
    "notes": ["nots", "ntes", "note"],
    "dataset": ["datset", "datasest", "dset"],
    "screenshot": ["screnshot", "screensht", "scrnshot"],
    "chapter": ["chaptr", "chpter", "ch"],
    "summary": ["sumary", "summry"],
    "receipt": ["reciept", "recipt"],
}

DOWNLOAD_TAGS = [
    "pdfcoffee.com_", "oceanofpdf.com_", "z-lib.org_", "sci-hub_",
    "yts.mx-", "1337x_", "rarbg-", "freemusicarchive_", "arxiv_",
    "slideshare-", "scribd_", "github-", "sourceforge_",
]

MESSY_SUFFIXES = [
    " (1)", " (2)", " (3)", "_copy", " - Copy", "_final", "_final_v2",
    "_final_final_v2", "_v2_edited", "_REV", "_NEW", "_clean",
]


def _make_date(rng: random.Random) -> str:
    y = rng.choice(YEARS)
    m = rng.choice(MONTHS_NUM)
    ms = rng.choice(MONTHS_SHORT)
    d = f"{rng.randint(1, 28):02d}"
    style = rng.randint(0, 5)
    if style == 0:
        return f"{y}-{m}-{d}"
    if style == 1:
        return f"{y}{m}{d}"
    if style == 2:
        return f"{d}-{m}-{y}"
    if style == 3:
        return f"{ms}{y}"
    if style == 4:
        return f"{y}_{m}"
    return f"{rng.choice(QUARTERS)}_{y}"


def _apply_casing(text: str, rng: random.Random) -> str:
    mode = rng.choices(
        ["keep", "lower", "upper", "title", "camel"],
        weights=[0.35, 0.30, 0.10, 0.15, 0.10],
        k=1,
    )[0]
    if mode == "keep":
        return text
    if mode == "lower":
        return text.lower()
    if mode == "upper":
        return text.upper()
    if mode == "title":
        return re.sub(r"[A-Za-z]+", lambda m: m.group(0).capitalize(), text)
    # camelCase
    parts = re.split(r"[_\-\s]+", text)
    if not parts:
        return text
    return parts[0].lower() + "".join(p.capitalize() for p in parts[1:] if p)


def _apply_separators(stem: str, rng: random.Random) -> str:
    sep = rng.choices(["_", "-", " ", ".", ""], weights=[0.40, 0.25, 0.18, 0.09, 0.08], k=1)[0]
    if sep == "_":
        return stem
    return re.sub(r"[_]+", sep, stem)


def _messify(stem: str, rng: random.Random, allow_dl_tag: bool = True) -> tuple[str, bool]:
    """Apply realistic messiness: typos, mixed seps, copy tags, random IDs."""
    changed = False
    low = stem.lower()
    if rng.random() < 0.35:
        for word, typos in TYPO_MAP.items():
            if word in low:
                idx = low.index(word)
                rep = rng.choice(typos)
                stem = stem[:idx] + rep + stem[idx + len(word):]
                changed = True
                break

    if rng.random() < 0.45:
        # Mix separators inconsistently
        tokens = re.split(r"[_\-\s]+", stem)
        out = []
        for i, tok in enumerate(tokens):
            out.append(tok)
            if i < len(tokens) - 1:
                out.append(rng.choice(["_", "-", " ", ".", ""]))
        stem = "".join(out)
        changed = True

    if allow_dl_tag and rng.random() < 0.22:
        stem = rng.choice(DOWNLOAD_TAGS) + stem
        changed = True

    if rng.random() < 0.40:
        stem = stem + rng.choice(MESSY_SUFFIXES)
        changed = True

    if rng.random() < 0.28:
        rand_id = "".join(rng.choices("0123456789abcdef", k=rng.choice([5, 6, 8])))
        stem = f"{stem}_{rand_id}"
        changed = True

    if not changed:
        stem = stem + rng.choice([" (1)", "_v2_final", f"_{rng.randint(10, 99)}"])
        changed = True
    return stem, changed


def _format_name(
    stem: str,
    ext: str,
    rng: random.Random,
    messy_prob: float = 0.30,
    allow_dl_tag: bool = True,
) -> tuple[str, bool]:
    stem = _apply_casing(stem, rng)
    stem = _apply_separators(stem, rng)
    is_messy = False
    if rng.random() < messy_prob:
        stem, is_messy = _messify(stem, rng, allow_dl_tag=allow_dl_tag)
    ext_out = ext.upper() if rng.random() < 0.06 else ext
    return f"{stem}.{ext_out}", is_messy


def _gen_acads(rng: random.Random) -> list[tuple[str, float, str, bool]]:
    """Generate all academic-related filenames: papers, lectures, exams, theses, assignments."""
    rows = []
    exts = ["pdf", "pdf", "pdf", "pdf", "pptx", "docx", "tex", "djvu", "md"]
    for _ in range(3600):
        style = rng.randint(0, 11)
        topic = rng.choice(RESEARCH_TOPICS)
        stopic = rng.choice(STUDY_TOPICS)
        course = rng.choice(COURSES)
        last = rng.choice(LAST_NAMES)
        venue = rng.choice(VENUES)
        yr = rng.choice(YEARS)
        ext = rng.choice(exts)
        if style == 0:
            stem = f"{yr[2:]}{rng.randint(1,12):02d}.{rng.randint(1000,99999):05d}v{rng.randint(1,4)}_{topic}"
            ext = "pdf"
            grp, base_conf = "acads_arxiv_id", 0.96
        elif style == 1:
            stem = f"{last}_et_al_{yr}_{topic}_{venue}"
            ext = "pdf"
            grp, base_conf = "acads_author_venue", 0.96
        elif style == 2:
            stem = f"{venue}_{yr}_{topic}_Camera_Ready"
            ext = "pdf"
            grp, base_conf = "acads_cameraready", 0.95
        elif style == 3:
            stem = f"Survey_on_{topic}_in_Modern_Systems"
            grp, base_conf = "acads_survey", 0.92
        elif style == 4:
            stem = f"{course}_Lecture_{rng.randint(1, 28):02d}_{stopic}"
            grp, base_conf = "acads_lecture", 0.95
        elif style == 5:
            stem = f"{course}_Assignment_{rng.randint(1, 8)}_{rng.choice(['Questions', 'Solutions', 'Rubric'])}"
            grp, base_conf = "acads_assignment", 0.94
        elif style == 6:
            stem = f"{course}_{rng.choice(['Midsem', 'Endsem', 'Quiz1', 'Quiz2', 'Midterm'])}_{yr}_{rng.choice(['Paper', 'Key', 'Solutions'])}"
            grp, base_conf = "acads_exam", 0.95
        elif style == 7:
            stem = f"{rng.choice(['PhD_Thesis', 'Masters_Dissertation', 'Course_Project', 'Term_Paper'])}_{last}_{yr}_{topic}"
            grp, base_conf = "acads_thesis", 0.94
        elif style == 8:
            stem = f"{course}_Lab_{rng.randint(1, 12)}_Manual_{stopic}"
            grp, base_conf = "acads_lab_manual", 0.93
        elif style == 9:
            stem = f"{course}_Syllabus_and_Course_Schedule_{yr}"
            grp, base_conf = "acads_syllabus", 0.94
        elif style == 10:
            stem = rng.choice([
                f"{course}_lec{rng.randint(1, 24):02d}",
                f"{course}_hw{rng.randint(1, 8)}_sol",
                f"{course}_tut{rng.randint(1, 12)}_qns",
                f"problem_set_{rng.randint(1, 10)}_{stopic.lower()}",
                f"seminar_slides_{topic.lower()}_{yr}",
            ])
            grp, base_conf = "acads_terse", 0.90
        else:
            if rng.random() < 0.5:
                prefix = rng.choice(["Etude_sur", "Tesis_de", "Vorlesung_zu"])
                stem = f"{prefix}_{topic}_{yr}_{last}"
                grp, base_conf = "acads_multilingual", 0.87
            else:
                stem = f"Dataset_Bias_Analysis_{venue}_{yr}_{last}"
                ext = "pdf"
                grp, base_conf = "acads_hard_dataset_word", 0.80
        fn, messy = _format_name(stem, ext, rng)
        conf = max(0.55, min(0.99, base_conf - (0.07 if messy else 0.0) + rng.uniform(-0.02, 0.02)))
        rows.append((fn, conf, grp, conf < 0.60))
    return rows


def _gen_books(rng: random.Random) -> list[tuple[str, float, str, bool]]:
    rows = []
    exts = ["pdf", "epub", "epub", "mobi", "azw3", "djvu", "cbz"]
    for _ in range(2500):
        style = rng.randint(0, 6)
        title = rng.choice(BOOK_TITLES)
        author = f"{rng.choice(FIRST_NAMES)}_{rng.choice(LAST_NAMES)}"
        pub = rng.choice(PUBLISHERS)
        yr = rng.choice(YEARS)
        ed = rng.choice(["1st_Edition", "2nd_Ed", "3rd_Edition", "4th_Ed", "Revised_Ed"])
        ext = rng.choice(exts)
        if style == 0:
            stem = f"{title}_{ed}_{pub}_{yr}"
            grp, base_conf = "books_publisher_ed", 0.95
        elif style == 1:
            stem = f"{author}_{title}_{yr}"
            grp, base_conf = "books_author_title", 0.92
        elif style == 2:
            stem = f"Handbook_of_{rng.choice(RESEARCH_TOPICS)}_{ed}"
            grp, base_conf = "books_handbook", 0.90
        elif style == 3:
            stem = f"Textbook_{title}_Vol_{rng.randint(1, 3)}"
            grp, base_conf = "books_textbook_vol", 0.93
        elif style == 4:
            # Pure ebook format
            stem = f"{title}_{author}"
            ext = rng.choice(["epub", "mobi", "azw3"])
            grp, base_conf = "books_ebook_fmt", 0.96
        elif style == 5:
            # Multilingual book
            prefix = rng.choice(["Manuel_de", "Libro_de", "Handbuch_der"])
            stem = f"{prefix}_{rng.choice(STUDY_TOPICS)}_{yr}"
            grp, base_conf = "books_multilingual", 0.84
        elif style == 6:
            # Comic / illustrated book or chapter excerpt
            stem = f"{title}_Chapter_{rng.randint(1, 14)}_Workbook"
            grp, base_conf = "books_chapter_workbook", 0.82
        elif style == 7:
            # Short clean book title without "Handbook"/"Edition" keywords
            short_book = rng.choice([
                "Deep_Work", "Atomic_Habits", "Clean_Code", "Thinking_Fast_and_Slow",
                "Zero_to_One", "Algorithms_Unlocked", "The_Phoenix_Project",
                "Designing_Interfaces", "Structure_and_Interpretation", "Linear_Algebra",
                "Quantum_Mechanics", "Statistical_Inference", "System_Design_Interview",
            ])
            stem = f"{short_book}_{rng.choice([rng.choice(LAST_NAMES), ''])}"
            stem = stem.rstrip("_")
            ext = rng.choice(["pdf", "epub", "mobi"])
            grp, base_conf = "books_short_title", 0.86
        fn, messy = _format_name(stem, ext, rng)
        conf = max(0.55, min(0.99, base_conf - (0.07 if messy else 0.0) + rng.uniform(-0.03, 0.03)))
        rows.append((fn, conf, grp, conf < 0.60))
    return rows


def _gen_notes(rng: random.Random) -> list[tuple[str, float, str, bool]]:
    """Generate general/personal/work notes distinct from formal Acads/ coursework."""
    rows = []
    exts = ["pdf", "md", "txt", "docx", "html"]
    note_topics = [
        "Architecture_Ideas", "Sprint_Planning", "Book_Highlights", "System_Design",
        "API_Endpoints", "Onboarding_Guide", "Travel_Checklist", "Reading_Summary",
        "Design_Review", "Weekly_Sync", "Interview_Prep", "Cheat_Sheet",
        "Linux_Commands", "Git_Workflow", "Docker_Tips", "SQL_Queries",
        "Product_Brainstorm", "Conference_Takeaways", "Project_Scratchpad", "Habit_Tracker",
    ]
    for _ in range(2500):
        style = rng.randint(0, 6)
        topic = rng.choice(note_topics)
        dt = _make_date(rng)
        ext = rng.choice(exts)
        if style == 0:
            stem = f"Meeting_Notes_{rng.choice(COMPANIES)}_{dt}"
            grp, base_conf = "notes_meeting", 0.94
        elif style == 1:
            stem = f"{topic}_Cheatsheet_QuickRef"
            grp, base_conf = "notes_cheatsheet", 0.93
        elif style == 2:
            stem = f"Reading_Notes_{topic}_{rng.choice(YEARS)}"
            grp, base_conf = "notes_reading", 0.92
        elif style == 3:
            stem = f"Revision_Notes_{topic}_v{rng.randint(1, 5)}"
            grp, base_conf = "notes_revision", 0.91
        elif style == 4:
            stem = f"Personal_Journal_{dt}_{topic}"
            grp, base_conf = "notes_journal", 0.90
        elif style == 5:
            stem = f"{topic}_Checklist_and_Ideas"
            grp, base_conf = "notes_checklist", 0.89
        else:
            prefix = rng.choice(["Apuntes", "Notizen", "Bloc_de_notas"])
            stem = f"{prefix}_{topic}_{dt}"
            grp, base_conf = "notes_multilingual", 0.86
        fn, messy = _format_name(stem, ext, rng)
        conf = max(0.55, min(0.99, base_conf - (0.08 if messy else 0.0) + rng.uniform(-0.03, 0.03)))
        rows.append((fn, conf, grp, conf < 0.60))
    return rows


def _gen_reports(rng: random.Random) -> list[tuple[str, float, str, bool]]:
    rows = []
    exts = ["pdf", "docx", "pptx", "xlsx", "md", "html"]
    for _ in range(2500):
        style = rng.randint(0, 6)
        comp = rng.choice(COMPANIES)
        subj = rng.choice(REPORT_SUBJECTS)
        dt = _make_date(rng)
        ext = rng.choice(exts)
        if style == 0:
            stem = f"{comp}_{subj}_Report_{dt}"
            grp, base_conf = "reports_corporate", 0.94
        elif style == 1:
            stem = f"Annual_Financial_Summary_{rng.choice(YEARS)}_{comp}"
            grp, base_conf = "reports_annual_summary", 0.92
        elif style == 2:
            stem = f"Incident_Postmortem_{comp}_{dt}"
            grp, base_conf = "reports_postmortem", 0.91
        elif style == 3:
            stem = f"PRD_{subj}_v{rng.randint(1, 5)}_{comp}"
            grp, base_conf = "reports_prd", 0.88
        elif style == 4:
            stem = f"Audit_Findings_and_Recommendations_{dt}"
            grp, base_conf = "reports_audit", 0.90
        elif style == 5:
            prefix = rng.choice(["Informe", "Rapport", "Bericht"])
            stem = f"{prefix}_{subj}_{dt}"
            grp, base_conf = "reports_multilingual", 0.85
        elif style == 6:
            stem = f"Project_Phase_{rng.randint(1, 4)}_Evaluation_{comp}"
            grp, base_conf = "reports_phase_eval", 0.86
        else:
            # Short / terse project & PRD reports
            stem = rng.choice([
                f"phase{rng.randint(1, 4)}_final_summary",
                f"sprint{rng.randint(1, 12)}_retrospective",
                f"{comp.lower()}_prd_v{rng.randint(1, 4)}",
                f"q{rng.randint(1, 4)}_{rng.choice(YEARS)}_audit",
                f"release_notes_v{rng.randint(1, 9)}_{rng.randint(0, 9)}",
                f"project_summary_{rng.choice(YEARS)}",
            ])
            ext = rng.choice(["pdf", "md", "txt", "docx"])
            grp, base_conf = "reports_terse", 0.85
        fn, messy = _format_name(stem, ext, rng)
        conf = max(0.55, min(0.99, base_conf - (0.08 if messy else 0.0) + rng.uniform(-0.03, 0.03)))
        rows.append((fn, conf, grp, conf < 0.60))
    return rows


def _gen_invoices(rng: random.Random) -> list[tuple[str, float, str, bool]]:
    rows = []
    exts = ["pdf", "pdf", "pdf", "png", "jpg", "xlsx", "csv", "html"]
    for _ in range(2500):
        style = rng.randint(0, 6)
        comp = rng.choice(COMPANIES)
        item = rng.choice(INVOICE_ITEMS)
        dt = _make_date(rng)
        inv_num = rng.randint(10000, 999999)
        ext = rng.choice(exts)
        if style == 0:
            stem = f"Invoice_{comp}_{dt}_#{inv_num}"
            grp, base_conf = "invoices_standard", 0.96
        elif style == 1:
            stem = f"INV-{rng.choice(YEARS)}-{inv_num}_{comp}"
            grp, base_conf = "invoices_inv_code", 0.95
        elif style == 2:
            stem = f"Receipt_{item}_{comp}_{dt}"
            grp, base_conf = "invoices_receipt", 0.94
        elif style == 3:
            stem = f"Monthly_Bill_{item}_{dt}"
            grp, base_conf = "invoices_bill", 0.92
        elif style == 4:
            stem = f"Tax_Invoice_GST_{comp}_{inv_num}"
            grp, base_conf = "invoices_tax_gst", 0.95
        elif style == 5:
            prefix = rng.choice(["Facture", "Rechnung", "Factura"])
            stem = f"{prefix}_{comp}_{dt}_{inv_num}"
            grp, base_conf = "invoices_multilingual", 0.90
        else:
            stem = f"Payment_Confirmation_{comp}_{inv_num}"
            ext = rng.choice(["png", "jpg", "pdf"])
            grp, base_conf = "invoices_payment_img", 0.87
        fn, messy = _format_name(stem, ext, rng)
        conf = max(0.55, min(0.99, base_conf - (0.07 if messy else 0.0) + rng.uniform(-0.03, 0.03)))
        rows.append((fn, conf, grp, conf < 0.60))
    return rows


def _gen_resumes(rng: random.Random) -> list[tuple[str, float, str, bool]]:
    rows = []
    exts = ["pdf", "pdf", "docx", "doc", "txt", "md"]
    for _ in range(2500):
        style = rng.randint(0, 5)
        name = f"{rng.choice(FIRST_NAMES)}_{rng.choice(LAST_NAMES)}"
        role = rng.choice(ROLES)
        yr = rng.choice(YEARS)
        comp = rng.choice(COMPANIES)
        ext = rng.choice(exts)
        if style == 0:
            stem = f"{name}_Resume_{yr}"
            grp, base_conf = "resumes_name_yr", 0.97
        elif style == 1:
            stem = f"{name}_CV_{role}"
            grp, base_conf = "resumes_cv_role", 0.96
        elif style == 2:
            stem = f"Resume_{name}_{comp}_Application"
            grp, base_conf = "resumes_company_app", 0.95
        elif style == 3:
            stem = f"Curriculum_Vitae_{name}_{yr}"
            grp, base_conf = "resumes_full_cv", 0.97
        elif style == 4:
            stem = f"{name}_Cover_Letter_and_Resume_{role}"
            grp, base_conf = "resumes_cover_letter", 0.93
        else:
            prefix = rng.choice(["Lebenslauf", "Hoja_de_Vida"])
            stem = f"{prefix}_{name}_{yr}"
            grp, base_conf = "resumes_multilingual", 0.90
        fn, messy = _format_name(stem, ext, rng)
        conf = max(0.60, min(0.99, base_conf - (0.07 if messy else 0.0) + rng.uniform(-0.02, 0.02)))
        rows.append((fn, conf, grp, False))
    return rows


def _gen_certificates(rng: random.Random) -> list[tuple[str, float, str, bool]]:
    rows = []
    exts = ["pdf", "pdf", "png", "jpg", "jpeg", "webp"]
    for _ in range(2500):
        style = rng.randint(0, 5)
        name = f"{rng.choice(FIRST_NAMES)}_{rng.choice(LAST_NAMES)}"
        ctype = rng.choice(CERT_TYPES)
        dt = _make_date(rng)
        tid = "".join(rng.choices("ABCDEF0123456789", k=8))
        ext = rng.choice(exts)
        if style == 0:
            stem = f"Certificate_{ctype}_{name}"
            grp, base_conf = "certs_completion", 0.95
        elif style == 1:
            stem = f"{ctype}_Verified_{tid}"
            grp, base_conf = "certs_verified_id", 0.91
        elif style == 2:
            stem = f"E_Ticket_{tid}_{rng.choice(['IndiGo', 'Lufthansa', 'Delta', 'Eurostar', 'IRCTC'])}"
            grp, base_conf = "certs_ticket", 0.93
        elif style == 3:
            stem = f"Boarding_Pass_{name}_{dt}"
            grp, base_conf = "certs_boarding", 0.94
        elif style == 4:
            stem = f"{name}_ID_Card_Scan_{tid[:4]}"
            ext = rng.choice(["png", "jpg", "pdf"])
            grp, base_conf = "certs_id_scan", 0.89
        else:
            prefix = rng.choice(["Certificado", "Zertifikat", "Attestation"])
            stem = f"{prefix}_{ctype}_{dt}"
            grp, base_conf = "certs_multilingual", 0.88
        fn, messy = _format_name(stem, ext, rng)
        conf = max(0.58, min(0.99, base_conf - (0.08 if messy else 0.0) + rng.uniform(-0.03, 0.03)))
        rows.append((fn, conf, grp, conf < 0.60))
    return rows


def _gen_datasets(rng: random.Random) -> list[tuple[str, float, str, bool]]:
    rows = []
    exts = ["csv", "csv", "json", "parquet", "xlsx", "tsv", "jsonl", "zip", "sqlite"]
    for _ in range(2500):
        style = rng.randint(0, 5)
        dom = rng.choice(DATASET_DOMAINS)
        split = rng.choice(["train", "test", "val", "raw", "cleaned", "full", "sample"])
        yr = rng.choice(YEARS)
        ext = rng.choice(exts)
        if style == 0:
            stem = f"{dom}_{split}_{yr}"
            grp, base_conf = "datasets_split_yr", 0.94
        elif style == 1:
            stem = f"{dom}_dataset_v{rng.randint(1, 5)}"
            grp, base_conf = "datasets_versioned", 0.95
        elif style == 2:
            stem = f"kaggle_{dom}_{rng.randint(10, 999)}k"
            grp, base_conf = "datasets_kaggle", 0.93
        elif style == 3:
            stem = f"{dom}_records_export_{_make_date(rng)}"
            grp, base_conf = "datasets_export", 0.91
        elif style == 4:
            stem = f"benchmark_{dom}_metrics_table"
            ext = rng.choice(["csv", "parquet", "jsonl"])
            grp, base_conf = "datasets_benchmark", 0.89
        elif style == 5:
            # Tabular/JSON/TXT data files without the word "dataset"
            entity = rng.choice(["player", "team", "match", "user", "order", "sensor", "city", "flight", "store", "stock"])
            metric = rng.choice(["stats", "rankings", "scores", "logs", "events", "prices", "metrics", "balances", "trips"])
            sub = rng.choice(["daily", "monthly", "global", "regional", "mens", "womens", "all", "2024", "2025"])
            stem = f"{entity}_{metric}_{sub}"
            ext = rng.choice(["csv", "json", "jsonl", "tsv", "txt", "parquet"])
            grp, base_conf = "datasets_tabular_plain", 0.87
        else:
            stem = f"{dom}_archive_data"
            ext = "zip"
            grp, base_conf = "datasets_zip", 0.82
        fn, messy = _format_name(stem, ext, rng)
        conf = max(0.55, min(0.99, base_conf - (0.07 if messy else 0.0) + rng.uniform(-0.03, 0.03)))
        rows.append((fn, conf, grp, conf < 0.60))
    return rows


def _gen_code(rng: random.Random) -> list[tuple[str, float, str, bool]]:
    rows = []
    exts = ["py", "js", "ts", "tsx", "jsx", "cpp", "c", "h", "rs", "go", "java", "sql", "sh", "css", "html", "yaml"]
    for _ in range(1500):
        style = rng.randint(0, 4)
        mod = rng.choice(CODE_MODULES)
        ext = rng.choice(exts)
        if style == 0:
            stem = f"{mod}"
            grp, base_conf = "code_module", 0.96
        elif style == 1:
            stem = f"test_{mod}"
            grp, base_conf = "code_tests", 0.97
        elif style == 2:
            stem = f"{mod}_v{rng.randint(1, 4)}"
            grp, base_conf = "code_versioned", 0.95
        elif style == 3:
            # Hard/misleading words in code filenames
            hard_mod = rng.choice([
                "invoice_generator", "report_exporter", "resume_parser",
                "certificate_verifier", "screenshot_capture", "movie_metadata_scraper",
                "song_lyrics_fetcher", "book_indexer", "dataset_loader",
            ])
            stem = f"{hard_mod}_{rng.choice(['util', 'helper', 'cli', 'core'])}"
            grp, base_conf = "code_hard_domain_words", 0.92
        elif style == 4:
            # Short / single-word frontend & backend source files (e.g. Search.jsx, api.js, schema.sql)
            short_code = rng.choice([
                "App", "Main", "Index", "Search", "Profile", "Settings", "Manage",
                "Audit", "Dashboard", "Router", "Server", "Client", "Schema",
                "Populate", "Migrate", "Styles", "Utils", "Config", "Worker",
            ])
            ext = rng.choice(["jsx", "tsx", "js", "ts", "py", "css", "html", "sql", "c", "go", "rs"])
            stem = short_code if ext in {"jsx", "tsx"} else short_code.lower()
            grp, base_conf = "code_short_component", 0.96
        else:
            stem = f"script_{rng.choice(['deploy', 'backup', 'migrate', 'lint', 'build'])}_{rng.randint(1, 99)}"
            ext = rng.choice(["sh", "py", "ps1", "yaml"])
            grp, base_conf = "code_scripts", 0.95
        fn, messy = _format_name(stem, ext, rng, messy_prob=0.25)
        conf = max(0.75, min(0.99, base_conf - (0.05 if messy else 0.0) + rng.uniform(-0.02, 0.02)))
        rows.append((fn, conf, grp, False))
    return rows


def _gen_installers(rng: random.Random) -> list[tuple[str, float, str, bool]]:
    rows = []
    exts = ["exe", "msi", "dmg", "pkg", "deb", "rpm", "apk", "AppImage", "msix"]
    archs = ["x64", "arm64", "win64", "x86_64", "amd64", "universal", "win10-win11"]
    for _ in range(1500):
        style = rng.randint(0, 3)
        app = rng.choice(INSTALLER_APPS)
        ver = f"{rng.randint(1, 24)}.{rng.randint(0, 19)}.{rng.randint(0, 9)}"
        arch = rng.choice(archs)
        ext = rng.choice(exts)
        if style == 0:
            stem = f"{app}-Setup-{ver}-{arch}"
            grp, base_conf = "inst_setup", 0.98
        elif style == 1:
            stem = f"{app}_{ver}_Installer"
            grp, base_conf = "inst_installer", 0.97
        elif style == 2:
            stem = f"install_{app}_{arch}_{ver}"
            grp, base_conf = "inst_prefix", 0.97
        elif style == 3:
            # Driver / SDK / WHQL / numeric-prefixed installers
            stem = f"{rng.randint(400, 699)}.{rng.randint(10, 99)}-driver-{arch}-international-whql"
            ext = rng.choice(["exe", "msi"])
            grp, base_conf = "inst_driver", 0.97
        else:
            stem = f"{app}-{ver}-release-{arch}"
            grp, base_conf = "inst_release", 0.95
        fn, messy = _format_name(stem, ext, rng, messy_prob=0.25)
        conf = max(0.80, min(0.99, base_conf - (0.04 if messy else 0.0) + rng.uniform(-0.02, 0.01)))
        rows.append((fn, conf, grp, False))
    return rows


def _gen_movies(rng: random.Random) -> list[tuple[str, float, str, bool]]:
    rows = []
    exts = ["mp4", "mkv", "avi", "mov", "webm", "srt"]
    for _ in range(2500):
        style = rng.randint(0, 5)
        title = f"{rng.choice(MOVIE_WORDS_A)}_{rng.choice(MOVIE_WORDS_B)}"
        yr = rng.choice(YEARS)
        tag = rng.choice(VIDEO_TAGS)
        ext = rng.choice(exts)
        if style == 0:
            stem = f"{title}_{yr}_{tag}"
            grp, base_conf = "movies_film_release", 0.94
        elif style == 1:
            s = rng.randint(1, 8)
            e = rng.randint(1, 22)
            stem = f"{title}_S{s:02d}E{e:02d}_{tag}"
            grp, base_conf = "movies_tv_episode", 0.96
        elif style == 2:
            stem = f"{title}_{yr}_Directors_Cut_{tag}"
            grp, base_conf = "movies_directors_cut", 0.95
        elif style == 3:
            stem = f"{title}_{yr}_Dual_Audio_Subtitles"
            grp, base_conf = "movies_dual_audio", 0.92
        elif style == 4:
            # Hard cases: misleading domain words inside movie/show titles
            hard_title = rng.choice([
                "The_Annual_Report", "Minority_Report", "Paper_Towns",
                "The_Jungle_Book", "Kill_Bill_Vol_1", "Death_Certificate",
                "Social_Network_Dataset", "Code_Breaker", "The_Invoice",
            ])
            stem = f"{hard_title}_{yr}_{tag}"
            ext = rng.choice(["mkv", "mp4", "srt"])
            grp, base_conf = "movies_hard_misleading", 0.80
        else:
            stem = f"{title}_Trailer_Official_{yr}_1080p"
            grp, base_conf = "movies_trailer", 0.87
        fn, messy = _format_name(stem, ext, rng)
        conf = max(0.55, min(0.99, base_conf - (0.07 if messy else 0.0) + rng.uniform(-0.03, 0.03)))
        rows.append((fn, conf, grp, conf < 0.60))
    return rows


def _gen_songs(rng: random.Random) -> list[tuple[str, float, str, bool]]:
    rows = []
    exts = ["mp3", "flac", "wav", "m4a", "aac", "ogg", "opus"]
    for _ in range(2500):
        style = rng.randint(0, 5)
        artist = rng.choice(ARTISTS)
        song = rng.choice(SONG_TITLES)
        ext = rng.choice(exts)
        if style == 0:
            stem = f"{artist}_-_{song}"
            grp, base_conf = "songs_artist_title", 0.92
        elif style == 1:
            stem = f"{rng.randint(1, 16):02d}_{song}_{artist}_320kbps"
            grp, base_conf = "songs_track_bitrate", 0.95
        elif style == 2:
            stem = f"{song}_{rng.choice(['Acoustic', 'Remix', 'Live_Session', 'Instrumental', 'Remastered'])}"
            grp, base_conf = "songs_edition", 0.93
        elif style == 3:
            stem = f"{artist}_{song}_Official_Audio"
            grp, base_conf = "songs_official_audio", 0.95
        elif style == 4:
            # Hard cases: misleading domain words in song titles
            hard_song = rng.choice([
                "Weather_Report_Blues", "Paper_Planes_Remix", "Blue_Notes_Freestyle",
                "Dollar_Bill_Anthem", "Broken_Resume_Ballad", "Open_Book_Acoustic",
                "Final_Invoice_Lofi", "Certificate_of_Love", "Movie_Star_Theme",
            ])
            stem = f"{artist}_{hard_song}_{rng.choice(['320kbps', 'Lossless', 'Audio'])}"
            grp, base_conf = "songs_hard_misleading", 0.78
        else:
            stem = f"Podcast_Episode_{rng.randint(1, 120)}_{song}"
            grp, base_conf = "songs_podcast_audio", 0.80
        fn, messy = _format_name(stem, ext, rng)
        conf = max(0.55, min(0.99, base_conf - (0.07 if messy else 0.0) + rng.uniform(-0.03, 0.03)))
        rows.append((fn, conf, grp, conf < 0.60))
    return rows


def _gen_screenshots(rng: random.Random) -> list[tuple[str, float, str, bool]]:
    rows = []
    exts = ["png", "png", "png", "jpg", "jpeg", "webp", "bmp"]
    for _ in range(2500):
        style = rng.randint(0, 5)
        app = rng.choice(SCREENSHOT_APPS)
        y = rng.choice(YEARS)
        m = rng.choice(MONTHS_NUM)
        d = f"{rng.randint(1, 28):02d}"
        hh = f"{rng.randint(0, 23):02d}"
        mm = f"{rng.randint(0, 59):02d}"
        ss = f"{rng.randint(0, 59):02d}"
        ext = rng.choice(exts)
        if style == 0:
            stem = f"Screenshot_{y}-{m}-{d}_{hh}{mm}{ss}"
            grp, base_conf = "scrn_os_timestamp", 0.98
        elif style == 1:
            stem = f"Screenshot_from_{y}-{m}-{d}_{hh}-{mm}-{ss}_{app}"
            grp, base_conf = "scrn_linux_app", 0.97
        elif style == 2:
            stem = f"Screen_Shot_{y}-{m}-{d}_at_{hh}.{mm}.{ss}"
            grp, base_conf = "scrn_macos", 0.97
        elif style == 3:
            stem = f"Snip_{app}_{y}{m}{d}_{rng.randint(1, 99)}"
            grp, base_conf = "scrn_snip", 0.92
        elif style == 4:
            stem = f"Capture_{app}_Bug_{rng.randint(100, 999)}"
            grp, base_conf = "scrn_capture_bug", 0.89
        else:
            prefix = rng.choice(["Captura_de_pantalla", "Bildschirmfoto", "Capture_ecran"])
            stem = f"{prefix}_{y}-{m}-{d}_{hh}{mm}"
            grp, base_conf = "scrn_multilingual", 0.92
        fn, messy = _format_name(stem, ext, rng, allow_dl_tag=False)
        conf = max(0.65, min(0.99, base_conf - (0.06 if messy else 0.0) + rng.uniform(-0.02, 0.02)))
        rows.append((fn, conf, grp, False))
    return rows


def _gen_misc(rng: random.Random) -> list[tuple[str, float, str, bool]]:
    """Generate ambiguous / unclassifiable / bad examples with true low confidence."""
    rows = []
    for _ in range(4500):
        style = rng.randint(0, 9)
        if style == 0:
            # Camera / phone photos
            stem = rng.choice([
                f"IMG_{rng.randint(1000, 9999)}",
                f"DSC_{rng.randint(1000, 9999)}",
                f"PXL_{rng.choice(YEARS)}{rng.choice(MONTHS_NUM)}{rng.randint(10,28)}_{rng.randint(100000,999999)}",
                f"IMG-{rng.choice(YEARS)}{rng.choice(MONTHS_NUM)}{rng.randint(10,28)}-WA{rng.randint(1,999):04d}",
            ])
            ext = rng.choice(["jpg", "jpeg", "png", "webp"])
            grp, conf = "misc_camera_img", rng.uniform(0.25, 0.48)
        elif style == 1:
            # Generic scans
            stem = rng.choice([
                f"scan{rng.randint(1, 9999):04d}",
                f"Scan_{rng.choice(YEARS)}{rng.choice(MONTHS_NUM)}{rng.randint(10,28)}_{rng.randint(1,99):02d}",
                f"Adobe_Scan_{rng.randint(1,28)}_{rng.choice(MONTHS_SHORT)}_{rng.choice(YEARS)}",
                f"CamScanner_{rng.randint(10,99)}-{rng.randint(10,99)}-{rng.choice(YEARS)}",
            ])
            ext = "pdf"
            grp, conf = "misc_scan_pdf", rng.uniform(0.22, 0.45)
        elif style == 2:
            # Keyboard smash / junk text
            junk = rng.choice(["asdf", "qwerty", "test", "temp", "untitled", "new_doc", "abc123", "foo_bar", "draft", "stuff"])
            stem = f"{junk}{rng.choice(['', f'_{rng.randint(1, 999)}', ' (1)', '_v2'])}"
            ext = rng.choice(["txt", "docx", "pdf", "md", "bin"])
            grp, conf = "misc_junk_text", rng.uniform(0.15, 0.40)
        elif style == 3:
            # UUIDs
            h = lambda n: "".join(rng.choices("0123456789abcdef", k=n))
            stem = f"{h(8)}-{h(4)}-4{h(3)}-{rng.choice('89ab')}{h(3)}-{h(12)}"
            ext = rng.choice(["pdf", "png", "jpg", "zip", "json", "bin", "dat"])
            grp, conf = "misc_uuid", rng.uniform(0.15, 0.35)
        elif style == 4:
            # Random hex / numeric IDs
            if rng.random() < 0.5:
                stem = "".join(rng.choices("0123456789abcdef", k=rng.choice([12, 16, 20])))
            else:
                stem = str(rng.randint(10000, 99999999))
            ext = rng.choice(["jpg", "png", "pdf", "zip", "mp4", "txt"])
            grp, conf = "misc_random_id", rng.uniform(0.15, 0.38)
        elif style == 5:
            # Generic browser download names
            stem = rng.choice(["download", "document", "file", "image", "attachment", "export", "output", "page"])
            if rng.random() < 0.7:
                stem += f" ({rng.randint(1, 15)})"
            ext = rng.choice(["pdf", "png", "jpg", "zip", "docx", "txt"])
            grp, conf = "misc_generic_dl", rng.uniform(0.20, 0.45)
        elif style == 6:
            # Ambiguous generic videos
            stem = rng.choice([
                f"VID_{rng.choice(YEARS)}{rng.choice(MONTHS_NUM)}{rng.randint(10,28)}_{rng.randint(100000,999999)}",
                f"WhatsApp_Video_{rng.choice(YEARS)}-{rng.choice(MONTHS_NUM)}-{rng.randint(10,28)}_at_{rng.randint(10,23)}.{rng.randint(10,59)}",
                f"recording_{rng.randint(1, 500)}",
                f"clip_{rng.randint(1, 99):02d}",
            ])
            ext = rng.choice(["mp4", "mov", "webm"])
            grp, conf = "misc_ambig_video", rng.uniform(0.30, 0.52)
        elif style == 7:
            # Ambiguous generic audio
            stem = rng.choice([
                f"audio_clip_{rng.randint(1, 200):03d}",
                f"voice_memo_{rng.randint(1, 99):02d}",
                f"REC_{rng.choice(YEARS)}{rng.choice(MONTHS_NUM)}{rng.randint(10,28)}_{rng.randint(10,99)}",
                f"PTT-{rng.choice(YEARS)}{rng.choice(MONTHS_NUM)}{rng.randint(10,28)}-WA{rng.randint(1,999):04d}",
            ])
            ext = rng.choice(["m4a", "wav", "ogg", "mp3"])
            grp, conf = "misc_ambig_audio", rng.uniform(0.30, 0.52)
        elif style == 8:
            # Web asset / cache / log / tmp files
            stem = f"{''.join(rng.choices('abcdefghijklmnopqrstuvwxyz0123456789_-', k=rng.randint(10, 18)))}"
            ext = rng.choice(["js.download", "tmp", "log", "dat", "bak", "part", "crdownload"])
            grp, conf = "misc_web_cache_tmp", rng.uniform(0.25, 0.50)
        else:
            # Generic archives / unknown bundles
            stem = f"{rng.choice(['archive', 'bundle', 'backup', 'folder', 'misc', 'pack'])}_{rng.randint(1, 999)}"
            ext = rng.choice(["zip", "tar.gz", "rar", "7z"])
            grp, conf = "misc_archive", rng.uniform(0.30, 0.54)

        fn = f"{stem}.{ext}"
        rows.append((fn, conf, grp, True))
    return rows


GENERATORS = {
    "Acads/": _gen_acads,
    "Books/": _gen_books,
    "Notes/": _gen_notes,
    "Reports/": _gen_reports,
    "Invoices/": _gen_invoices,
    "Resumes/": _gen_resumes,
    "Certificates/": _gen_certificates,
    "Datasets/": _gen_datasets,
    "Code/": _gen_code,
    "Installers/": _gen_installers,
    "Movies/": _gen_movies,
    "Songs/": _gen_songs,
    "Screenshots/": _gen_screenshots,
    "Misc/": _gen_misc,
}


def load_real_filenames(real_csv: Path) -> set[str]:
    if not real_csv.exists():
        return set()
    with real_csv.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        return {row["filename"].strip().lower() for row in reader if row.get("filename")}


def build_dataset(seed: int, out_dir: Path, val_ratio: float = 0.2) -> None:
    rng = random.Random(seed)
    real_names = load_real_filenames(out_dir / "real.csv")

    seen_filenames: set[str] = set()
    dups_removed = 0
    real_collisions_skipped = 0
    all_rows: list[dict[str, str]] = []

    for label in LABELS:
        target = TARGET_COUNTS[label]
        candidates = GENERATORS[label](rng)
        rng.shuffle(candidates)
        kept = 0
        for fn, conf, grp, needs_rev in candidates:
            if kept >= target:
                break
            key = fn.lower()
            if key in real_names:
                real_collisions_skipped += 1
                continue
            if key in seen_filenames:
                dups_removed += 1
                continue
            seen_filenames.add(key)
            # Subdivide template family into 4 sub-groups based on stem prefix
            # so near-copies stay together while enabling a clean ~80/20 split.
            bucket = (sum(ord(c) for c in fn[:8]) % 4) + 1
            sub_grp = f"{grp}_{bucket:02d}"
            all_rows.append(
                {
                    "filename": fn,
                    "label": label,
                    "confidence": f"{conf:.2f}",
                    "source": "synthetic",
                    "group": sub_grp,
                    "needs_review": str(needs_rev).lower(),
                }
            )
            kept += 1
        if kept < target:
            raise RuntimeError(f"Only generated {kept}/{target} unique rows for {label}")

    # Split by group within each label so NO group appears in both train and val
    by_group: dict[str, list[dict[str, str]]] = defaultdict(list)
    for r in all_rows:
        by_group[r["group"]].append(r)

    label_to_groups: dict[str, list[str]] = defaultdict(list)
    for grp, grp_rows in by_group.items():
        # Each group belongs to a single label
        label_to_groups[grp_rows[0]["label"]].append(grp)

    train_rows: list[dict[str, str]] = []
    val_rows: list[dict[str, str]] = []

    for label in LABELS:
        grps = sorted(label_to_groups[label])
        rng.shuffle(grps)
        total_label = sum(len(by_group[g]) for g in grps)
        val_target = int(round(total_label * val_ratio))
        val_count = 0
        for i, g in enumerate(grps):
            # Ensure at least 1 group in train and 1 in val when >=2 groups exist
            remaining_groups = len(grps) - i
            if val_count < val_target and (remaining_groups > 1 or val_count == 0):
                val_rows.extend(by_group[g])
                val_count += len(by_group[g])
            else:
                train_rows.extend(by_group[g])

    rng.shuffle(train_rows)
    rng.shuffle(val_rows)

    out_dir.mkdir(parents=True, exist_ok=True)
    fieldnames = ["filename", "label", "confidence", "source", "group", "needs_review"]
    for fname, subset in [("train.csv", train_rows), ("val.csv", val_rows)]:
        with (out_dir / fname).open("w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fieldnames)
            w.writeheader()
            w.writerows(subset)

    train_groups = {r["group"] for r in train_rows}
    val_groups = {r["group"] for r in val_rows}
    overlap = train_groups & val_groups

    print(f"Seed: {seed}")
    print(f"Total synthetic rows: {len(all_rows)} (train={len(train_rows)}, val={len(val_rows)})")
    print(f"Duplicates removed: {dups_removed}")
    print(f"Real-name collisions skipped: {real_collisions_skipped}")
    print(f"Group overlap (train vs val): {len(overlap)}")
    print("\nCounts per label (train / val / total):")
    tr_c = Counter(r["label"] for r in train_rows)
    va_c = Counter(r["label"] for r in val_rows)
    for lbl in LABELS:
        print(f"  {lbl:14s} train={tr_c[lbl]:4d}  val={va_c[lbl]:4d}  total={tr_c[lbl] + va_c[lbl]:4d}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate synthetic filename dataset.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-dir", type=Path, default=Path("data"))
    parser.add_argument("--val-ratio", type=float, default=0.20)
    args = parser.parse_args()
    build_dataset(seed=args.seed, out_dir=args.out_dir, val_ratio=args.val_ratio)


if __name__ == "__main__":
    main()
