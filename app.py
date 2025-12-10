import streamlit as st
import validators

from langchain.prompts import PromptTemplate
from langchain.chains.summarize import load_summarize_chain
from langchain_groq import ChatGroq
from langchain.document_loaders import YoutubeLoader, UnstructuredURLLoader




st.set_page_config(page_title="URL and YouTube Video Summarizer", layout="wide")
st.title("🌐 URL and YouTube Video Summarizer")
st.subheader("Summarize URLs")


with st.sidebar:
    groq_api_key = st.text_input("Groq API KEY", type="password")

url=st.text_input("Enter a yt vid or website url")

# LLM and promptTemplate
llm = ChatGroq(api_key=groq_api_key, model="Gemma-7b-It")

prompt_template="""
Prvide a concise summary for the following in 300 words:
Content: {text}

"""
prompt = PromptTemplate(input_variables=["text"], template=prompt_template)


# main work
if st.button("Summarize"):
    if not groq_api_key.strip() or url.strip():
        st.error("Please give all proper information")
    elif not validators.url(url):
        st.error("Enter a valid URL")

    else:
        try:
            with st.spinner("Waiting..."):

                if "youtube.com" in url:
                    loader = YoutubeLoader.from_youtube_url(url, add_video_info=True)
                else:
                    loader = UnstructuredURLLoader(urls=[url], ssl_verify=True, headers={"User-Agent":"Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/92.0.4515.159 Safari/537.36"})

                docs = loader.load()

                chain = load_summarize_chain(llm, chain_type="stuff", prompt=prompt)
                output_summary = chain.invoke(docs)

                st.success(output_summary)

        except Exception as e:
            st.exception(f"Exception: {e}")