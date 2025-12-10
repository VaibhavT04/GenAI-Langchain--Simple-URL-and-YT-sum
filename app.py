import streamlit as st
import validators
import re
from langchain.prompts import PromptTemplate
from langchain.chains.summarize import load_summarize_chain
from langchain_groq import ChatGroq
from langchain_community.document_loaders import UnstructuredURLLoader
from youtube_transcript_api import YouTubeTranscriptApi
from langchain.schema import Document
import yt_dlp



st.set_page_config(page_title="URL and YouTube Video Summarizer")
st.title("🌐 URL and YouTube Video Summarizer")
st.subheader("Summarize URLs")




with st.sidebar:
    groq_api_key = st.text_input("Groq API KEY", value="", type="password")

url = st.text_input("Enter a yt vid or website url")

prompt_template = """
Prvide a concise summary for the following in 300 words:
Content: {text}
"""

prompt = PromptTemplate(input_variables=["text"], template=prompt_template)

def extract_video_id(url: str):
    m = re.search(r"(?:v=|\/)([A-Za-z0-9_-]{11})", url)
    return m.group(1) if m else None


def get_youtube_data(url: str):
    vid = extract_video_id(url)
    if not vid:
        return None
    with yt_dlp.YoutubeDL({"quiet": True, "skip_download": True}) as ydl:
        info = ydl.extract_info(url, download=False)
    title = info.get("title", "") or ""
    desc = info.get("description", "") or ""
    try:
        transcript = YouTubeTranscriptApi.get_transcript(vid)
        transcript_text = " ".join([t["text"] for t in transcript])
    except Exception:
        transcript_text = ""
    return f"Title: {title}\n\nDescription:\n{desc}\n\nTranscript:\n{transcript_text}"




if st.button("Summarize"):
    if not groq_api_key.strip() or not url.strip():
        st.error("Please give all proper information")
    elif not validators.url(url):
        st.error("Enter a valid URL")
    else:
        try:
            with st.spinner("Waiting..."):
                llm = ChatGroq(model="llama-3.1-8b-instant", groq_api_key=groq_api_key)

                if "youtube.com" in url or "youtu.be" in url:
                    text = get_youtube_data(url)
                    if not text:
                        st.error("Could not fetch YouTube data/transcript.")
                        docs = []
                    else:
                        docs = [Document(page_content=text)]
                else:
                    loader = UnstructuredURLLoader(
                        urls=[url],
                        ssl_verify=True,
                        headers={"User-Agent":"Mozilla/5.0"}
                    )
                    docs = loader.load()

                if docs:
                    chain = load_summarize_chain(llm, chain_type="stuff", prompt=prompt)
                    output = chain.invoke({"input_documents": docs})
                    st.success(output.get("output_text", "No output_text found"))

        except Exception as e:
            st.error(f"Exception: {e}")
            st.exception(e)
