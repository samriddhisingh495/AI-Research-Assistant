
import os
import gradio as gr
import tempfile
from dotenv import load_dotenv
from google import genai
from duckduckgo_search import DDGS

# Load API Key
load_dotenv()
API_KEY = os.getenv("GOOGLE_API_KEY")

client = genai.Client(api_key=API_KEY)

MODEL = "gemini-3.5-flash-lite"


# AGENT 1: WEB RESEARCHER
def web_researcher(topic):
    results = DDGS().text(topic, max_results=6)

    research_data = []

    for result in results:
        research_data.append(
            f"Title: {result.get('title', '')}\n"
            f"Summary: {result.get('body', '')}\n"
            f"URL: {result.get('href', '')}"
        )

    return "\n\n".join(research_data)


# AGENT 2: SUMMARIZER
def summarizer(topic, research_data):
    prompt = f"""
    You are an AI Research Summarizer.

    Topic: {topic}

    Research findings:
    {research_data}

    Summarize the findings into:
    1. Main points
    2. Important facts
    3. Key observations
    4. Overall understanding

    Use only the provided research findings.
    """

    response = client.models.generate_content(
        model=MODEL,
        contents=prompt
    )

    return response.text


# AGENT 3: REPORT WRITER
def report_writer(topic, summary):
    prompt = f"""
    You are a professional research report writer.

    Create a structured research report on:
    {topic}

    Use this research summary:
    {summary}

    Include:
    1. Title
    2. Introduction
    3. Research Overview
    4. Key Findings
    5. Analysis
    6. Conclusion

    Write in clear professional language.
    Do not invent facts or references.
    """

    response = client.models.generate_content(
        model=MODEL,
        contents=prompt
    )

    return response.text
def save_report(report):
    file = tempfile.NamedTemporaryFile(
        mode="w",
        suffix=".md",
        delete=False,
        encoding="utf-8"
    )
    file.write(report)
    file.close()
    return file.name

# MAIN MULTI-AGENT WORKFLOW
def run_research(topic):
    if not topic.strip():
        return "Please enter a research topic.", "", "", None

    try:
        research = web_researcher(topic)

        if not research.strip():
            return "No web results found.", "", "", None

        summary = summarizer(topic, research)
        report = report_writer(topic, summary)
        report_file = save_report(report)

        return research, summary, report, report_file

    except Exception as e:
        return f"Error: {str(e)}", "", "", None
# GRADIO INTERFACE
with gr.Blocks(
    title="AI Research Assistant",
    theme=gr.themes.Soft()
) as app:

    gr.Markdown("""
    <div style="text-align:center; padding:25px;">
        <h1 style="font-size:38px;">🔬 AI Research Assistant</h1>
        <p style="font-size:17px;">
            Your intelligent multi-agent research workspace
        </p>
        <p style="color:gray;">
            Search • Analyze • Summarize • Generate Reports
        </p>
    </div>
    """)

    topic_input = gr.Textbox(
        label="📝 Enter Your Research Topic",
        placeholder="e.g. Impact of AI on Education, Climate Change, Cybersecurity...",
        lines=2
    )

    research_button = gr.Button(
        "🚀 Start Research",
        variant="primary",
        size="lg"
    )

    gr.Markdown("## 🌐 Agent 1 — Web Research")
    research_output = gr.Textbox(
        label="Web Research Findings",
        lines=10
    )

    gr.Markdown("## 🧠 Agent 2 — AI Summary")
    summary_output = gr.Textbox(
        label="AI Summary",
        lines=8
    )

    gr.Markdown("## 📑 Agent 3 — Research Report")
    report_output = gr.Markdown(
        label="Generated Research Report"
    )

    download_output = gr.File(
        label="📥 Download Research Report"
    )

    research_button.click(
        fn=run_research,
        inputs=topic_input,
        outputs=[
            research_output,
            summary_output,
            report_output,
            download_output
        ]
    )


if __name__ == "__main__":
    app.launch()

