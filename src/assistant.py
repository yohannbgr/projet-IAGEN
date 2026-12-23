"""Assistant de rédaction : rapport structuré à partir des résultats mesurés.

Principe : le code calcule les constats (numérotés [Cxx]) depuis resultats_finaux.json.
Un petit modèle de langage local peut proposer une synthèse ; chacune de ses phrases est
contrôlée. Une personne valide ensuite le rapport.
"""
import json
import re
from datetime import date
from pathlib import Path

MODEL_ID = "Qwen/Qwen2.5-1.5B-Instruct"   # licence Apache 2.0
METRICS = {"auroc": "AUROC", "rappel": "rappel", "precision": "précision", "f1": "F1"}
TYPES = {"crack": "fissures", "cut": "coupures", "hole": "trous", "print": "marquages"}


def load_results(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def fr(value, digits=4):
    # Une borne très proche de zéro garde un chiffre de plus pour rester lisible.
    if value != 0 and round(value, digits) == 0:
        digits += 1
    return f"{value:.{digits}f}".replace(".", ",")


def pct(value):
    return f"{100 * value:.1f}".replace(".", ",") + " %"


def build_facts(results):
    """Liste de constats {id, section, text}. Tous les chiffres viennent du fichier."""
    facts = []

    def add(section, text):
        facts.append({"id": f"C{len(facts) + 1:02d}", "section": section, "text": text})

    main = results["scenarios_principaux"]
    secondary = results["scenarios_secondaires"]
    reference = main[0]
    size, config = results["taille_test"], results["config_detecteur"]
    intervals = {(r["scenario"], r["metrique"]): r for r in results["test_intervalles"]}

    add("protocole", f"Catégorie étudiée : {results['categorie']}. Le test réel contient "
                     f"{size['defauts']} images avec défaut et {size['normales']} images normales.")
    add("protocole", f"Défauts réels d'entraînement par type : {results['defauts_reels_par_type']}.")
    add("protocole", f"Détecteur : ResNet18, {config['steps']} itérations, images de {config['image_size']} pixels, "
                     f"{len(results['graines'])} graines.")
    for lot, counts in results["lots_synthetiques"].items():
        add("protocole", f"Lot synthétique {lot} : {counts['defauts']} défauts et {counts['controles']} contrôles, "
                         f"dont {counts['defauts_rates']} défauts notés ratés à l'examen visuel.")
    opened = results["ouvertures_du_test"]
    add("protocole", f"Nombre d'ouvertures du test : {opened}.")

    for scenario in main + secondary:
        section = "principal" if scenario in main else "secondaire"
        values = ", ".join(f"{label} {fr(intervals[scenario, key]['valeur'])}" for key, label in METRICS.items())
        add(section, f"Scénario {scenario} (moyenne des graines) : {values}, "
                     f"fausses alertes {pct(results['test_fausses_alertes'][scenario])}.")
        runs = [r["f1"] for r in results["test_par_graine"] if r["scenario"] == scenario]
        add(section, f"Scénario {scenario} : le F1 varie de {fr(min(runs))} à {fr(max(runs))} selon la graine.")
        if scenario == reference:
            continue
        for key, label in METRICS.items():
            row = intervals[scenario, key]
            low, high = row["diff_ic_bas"], row["diff_ic_haut"]
            verdict = "exclut zéro" if low > 0 or high < 0 else "contient zéro"
            add(section, f"Scénario {scenario} contre {reference}, {label} : différence {fr(row['difference'])}, "
                         f"intervalle à 95 % [{fr(low)} ; {fr(high)}], qui {verdict}.")

    for scenario in main + secondary:
        values = ", ".join(f"{name} {fr(results['test_rappel_par_type'][kind][scenario], 2)}"
                           for kind, name in TYPES.items())
        add("types", f"Rappel par type pour {scenario} : {values}.")

    for row in results["diagnostic_synthetiques"]:
        values = ", ".join(f"{name} {pct(row[kind])}" for kind, name in TYPES.items())
        add("diagnostic", f"Détecteur {reference} appliqué au lot {row['lot']}, {row['mesure']} : {values}.")
    return facts


def conclusions(results):
    """Conclusion calculée par des règles fixes (sans modèle de langage)."""
    main = results["scenarios_principaux"]
    intervals = {(r["scenario"], r["metrique"]): r for r in results["test_intervalles"]}
    lines = []
    for scenario in main[1:]:
        better = [label for key, label in METRICS.items() if intervals[scenario, key]["diff_ic_bas"] > 0]
        worse = [label for key, label in METRICS.items() if intervals[scenario, key]["diff_ic_haut"] < 0]
        if better:
            lines.append(f"{scenario} : amélioration ({', '.join(better)}), intervalle excluant zéro.")
        if worse:
            lines.append(f"{scenario} : baisse ({', '.join(worse)}), intervalle excluant zéro.")
        if not better and not worse:
            lines.append(f"{scenario} : aucune différence démontrée avec {main[0]}.")
        elif not better:
            lines.append(f"{scenario} : aucune amélioration démontrée.")
    return lines


LIMITS = [
    "Les défauts de développement viennent du test officiel MVTec AD : les scores ne se comparent pas au benchmark.",
    "Une seule catégorie et un petit test : un effet faible ne peut être ni démontré ni exclu.",
    "De nombreux intervalles sont calculés sans correction de multiplicité.",
    "Un intervalle réduit à un point (aucune erreur observée) ne signifie pas une certitude.",
    "L'examen visuel des images synthétiques est manuel et subjectif.",
    "Les images synthétiques dérivent de très peu de défauts réels, leur diversité est limitée.",
    "Données MVTec AD sous licence CC BY-NC-SA 4.0 : usage non commercial.",
]


# ---------------------------------------------------------------- Modèle de langage et contrôles

def build_prompt(facts):
    kept = [f for f in facts if f["section"] == "principal"]
    listing = "\n".join(f"[{f['id']}] {f['text']}" for f in kept)
    return [
        {"role": "system", "content":
            "Tu rédiges en français un compte rendu d'essais de contrôle qualité. "
            "Tu utilises uniquement les constats fournis. Tu recopies les chiffres exactement, "
            "sans les arrondir et sans rien calculer. Si un intervalle contient zéro, la différence "
            "n'est pas démontrée. Une phrase par ligne, et chaque ligne se termine par les "
            "identifiants des constats utilisés, par exemple [C07]."},
        {"role": "user", "content":
            f"Constats :\n{listing}\n\nÉcris cinq lignes de synthèse puis deux lignes de recommandation."},
    ]


NUMBER = re.compile(r"(?<![\w.,])[-−]?\d+(?:[.,]\d+)?")
CITATION = re.compile(r"\[\s*(C\d+(?:\s*[,;]\s*C\d+)*)\s*\]")
NAMES = re.compile(r"reel_\w+|diffusion|vae", re.IGNORECASE)
SENSITIVE = re.compile(r"significati|am[ée]lior|meilleur|sup[ée]rieur|inf[ée]rieur|d[ée]grad|prouv|d[ée]montr|"
                       r"augment|diminu|baisse|hausse", re.IGNORECASE)


def numbers(text):
    return {float(n.replace(",", ".").replace("−", "-")) for n in NUMBER.findall(text)}


def check_line(line, facts_by_id):
    """Retourne (acceptée, motif, à_relire)."""
    cited = [c.strip() for group in CITATION.findall(line) for c in re.split("[,;]", group)]
    body = CITATION.sub("", line).strip()
    if not cited:
        return False, "aucun constat cité", False
    unknown = [c for c in cited if c not in facts_by_id]
    if unknown:
        return False, f"constat inexistant : {', '.join(unknown)}", False
    source = " ".join(facts_by_id[c]["text"] for c in cited)
    wrong = numbers(body) - numbers(source)
    if wrong:
        return False, f"chiffre absent des constats cités : {sorted(wrong)}", False
    known = source.lower()
    foreign = [n for n in NAMES.findall(body) if n.lower() not in known]
    if foreign:
        return False, f"scénario absent des constats cités : {', '.join(foreign)}", False
    return True, "", bool(SENSITIVE.search(body))


def check_text(text, facts):
    by_id = {f["id"]: f for f in facts}
    checked = []
    for raw in text.splitlines():
        line = raw.strip().lstrip("-*• ").strip()
        if not line or line.endswith(":") or line.startswith("#"):
            continue
        accepted, reason, review = check_line(line, by_id)
        checked.append({"phrase": line, "acceptee": accepted, "motif": reason, "a_relire": review,
                        "retenue": accepted and not review})
    return checked


def llm_generator(model_id=MODEL_ID, device=None, max_new_tokens=500, seed=0):
    """Charge le modèle local et retourne une fonction messages -> texte."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(model_id).to(device).eval()
    if device == "cuda":
        model = model.half()

    def generate(messages):
        torch.manual_seed(seed)
        inputs = tokenizer.apply_chat_template(messages, add_generation_prompt=True,
                                               return_tensors="pt", return_dict=True).to(device)
        with torch.no_grad():
            output = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False,
                                    pad_token_id=tokenizer.eos_token_id)
        return tokenizer.decode(output[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True)

    return generate


# ---------------------------------------------------------------- Rapport

def build_report(results, checked=None, notes=(), validator="", today=None):
    """Rapport Markdown. Sans nom de validateur, il reste un brouillon."""
    facts = build_facts(results)
    status = (f"Validé par {validator.strip()} le {today or date.today().isoformat()}"
              if validator.strip() else "BROUILLON - non validé")
    out = ["# Rapport : apport des images synthétiques à la détection de défauts", "",
           f"**Statut : {status}**", "", f"**Question** : {results['question']}", ""]

    def section(title, key):
        out.extend([f"## {title}", ""])
        out.extend(f"- [{f['id']}] {f['text']}" for f in facts if f["section"] == key)
        out.append("")

    section("Protocole", "protocole")
    out.extend(["## Conclusion (règles fixes)", ""])
    out.extend(f"- {line}" for line in conclusions(results))
    out.append("")
    accepted = [c for c in (checked or []) if c["acceptee"] and c["retenue"]]
    if accepted:
        out.extend(["## Synthèse proposée par le modèle de langage", "",
                    "Phrases dont les chiffres et les citations ont été contrôlés automatiquement. "
                    "Le contrôle automatique ne vérifie pas le raisonnement.", ""])
        out.extend(f"- {c['phrase']}" for c in accepted)
        out.append("")
    section("Résultats principaux", "principal")
    section("Résultats secondaires (exploratoires)", "secondaire")
    section("Rappel par type de défaut", "types")
    section("Diagnostic des images synthétiques", "diagnostic")
    out.extend(["## Limites", ""])
    out.extend(f"- {text}" for text in LIMITS)
    out.extend(f"- Note de l'auteur : {text}" for text in notes)
    out.append("")
    return "\n".join(out)
