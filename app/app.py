"""Interface Gradio. Lancement depuis la racine du projet : python app/app.py"""
import os
import tempfile
from pathlib import Path

os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")
import gradio as gr
import pandas as pd

import inference
from assistant import build_report

results = inference.load_results(inference.RESULTS_PATH)
SCENARIOS = inference.available_scenarios(results)
CACHE = {}


def write_temp(text, name):
    path = Path(tempfile.mkdtemp()) / name
    path.write_text(text, encoding="utf-8")
    return str(path)


def on_analyse(path, scenario):
    try:
        if not scenario:
            raise inference.InputError("Aucun modèle disponible : copier les poids dans data/modeles/.")
        if scenario not in CACHE:
            CACHE[scenario] = inference.load_models(results, scenario)
        analysis = inference.analyse(path, CACHE[scenario], results, scenario)
    except inference.InputError as error:
        return None, f"**Erreur :** {error}", None, None, None
    except Exception as error:      # dernier filet : pas de trace technique à l'écran
        print(repr(error))
        return None, "**Erreur inattendue.** Le détail est affiché dans le terminal.", None, None, None
    text = f"## {analysis['verdict']}\n"
    text += "".join(f"\n- Attention : {w}" for w in analysis["avertissements"])
    text += "\n\nCet avis doit être vérifié par une personne."
    table = pd.DataFrame(analysis["essais"])
    table[["score", "seuil"]] = table[["score", "seuil"]].round(4)
    image = analysis.pop("image")
    return image, text, table, analysis, None


def on_export(analysis, decision, reviewer, comment):
    if analysis is None:
        raise gr.Error("Analyser une image avant d'exporter.")
    text = inference.image_report(analysis, decision, reviewer, comment)
    return write_temp(text, "rapport_inspection.md")


def reset():
    # Une nouvelle image ou un nouveau modèle annule le résultat et la signature précédents.
    return None, "", None, None, None, None, "", ""


saved = inference.ROOT / "results" / "rapport_resultats.md"
evaluation = saved.read_text(encoding="utf-8") if saved.is_file() else build_report(results)

with gr.Blocks(title="GenAI Quality Lab") as demo:
    gr.Markdown("# GenAI Quality Lab - contrôle visuel de noisettes\n"
                "Prototype pédagogique, à ne pas utiliser pour une décision réelle sans vérification.")
    with gr.Tab("Analyser une image"):
        state = gr.State(None)
        with gr.Row():
            with gr.Column():
                file = gr.File(label="Image (png, jpg, bmp)", type="filepath")
                scenario = gr.Dropdown(SCENARIOS, value=SCENARIOS[0] if SCENARIOS else None,
                                       label="Modèle (données d'entraînement)")
                button = gr.Button("Analyser", variant="primary")
            with gr.Column():
                preview = gr.Image(label="Image analysée", interactive=False)
        verdict = gr.Markdown()
        table = gr.Dataframe(label="Détail par graine", interactive=False)
        gr.Markdown("### Validation humaine et export")
        decision = gr.Radio(["Défectueux", "Conforme", "Indécis"], label="Ma décision")
        reviewer = gr.Textbox(label="Nom du validateur")
        comment = gr.Textbox(label="Commentaire", lines=2)
        export = gr.Button("Exporter le rapport")
        output = gr.File(label="Rapport à télécharger")

        button.click(on_analyse, [file, scenario], [preview, verdict, table, state, output])
        for component in (file, scenario):
            component.change(reset, None, [preview, verdict, table, state, output,
                                           decision, reviewer, comment])
        export.click(on_export, [state, decision, reviewer, comment], output)
    with gr.Tab("Résultats de l'évaluation"):
        gr.File(value=write_temp(evaluation, "rapport_resultats.md"), label="Télécharger le rapport")
        gr.Markdown(evaluation)

if __name__ == "__main__":
    demo.launch()
