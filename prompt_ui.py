# from langchain_google_genai import ChatGoogleGenerativeAI
# from dotenv import load_dotenv
# import streamlit as st
# from langchain_core.prompts import PromptTemplate

# load_dotenv()
# model = ChatGoogleGenerativeAI(model="gemini-3.8-flash")

# st.header("Research Tool")

# paper_input = st.selectbox(
#     "Select Research Paper Name",
#     [
#         "Attention Is All You Need",
#         "BERT: Pre-training of Deep Bidirectional Transformers",
#         "GPT-3: Language Models are Few-Shot Learners",
#         "Diffusion Models Beat GANs on Image Synthesis",
#     ],
# )

# style_input = st.selectbox(
#     "Select Explanation Style",
#     ["Beginner-Friendly", "Technical", "Code-Oriented", "Mathematical"],
# )

# length_input = st.selectbox(
#     "Select Explanation Length",
#     [
#         "Short (1-2 paragraphs)",
#         "Medium (3-5 paragraphs)",
#         "Long (detailed explanation)",
#     ],
# )

# # template
# template = PromptTemplate(
#     template="""
# Please summarize the research paper titled "{paper_input}" with the following specifications:
# Explanation Style: {style_input}
# Explanation Length: {length_input}
# 1. Mathematical Details:
#    - Include relevant mathematical equations if present in the paper.
#    - Explain the mathematical concepts using simple, intuitive code snippets where applicable.
# 2. Analogies:
#    - Use relatable analogies to simplify complex ideas.
# If certain information is not available in the paper, respond with: "Insufficient information available" instead of guessing.
# Ensure the summary is clear, accurate, and aligned with the provided style and length.
# """,
#     input_variables=["paper_input", "style_input", "length_input"],
#     validate_template=True,
# )

# # fill the placeholders
# prompt = template.invoke(
#     {
#         "paper_input": paper_input,
#         "style_input": style_input,
#         "length_input": length_input,
#     }
# )

# if st.button("Summarize"):
#     result = model.invoke(prompt)
#     st.write(result.content)


from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv
import streamlit as st
from langchain_core.prompts import PromptTemplate

# Load environment variables
load_dotenv()

# Gemini model
model = ChatGoogleGenerativeAI(model="gemini-3.8-flash")

st.header("Research Tool")

paper_input = st.selectbox(
    "Select Research Paper Name",
    [
        "Attention Is All You Need",
        "BERT: Pre-training of Deep Bidirectional Transformers",
        "GPT-3: Language Models are Few-Shot Learners",
        "Diffusion Models Beat GANs on Image Synthesis",
    ],
)

style_input = st.selectbox(
    "Select Explanation Style",
    ["Beginner-Friendly", "Technical", "Code-Oriented", "Mathematical"],
)

length_input = st.selectbox(
    "Select Explanation Length",
    [
        "Short (1-2 paragraphs)",
        "Medium (3-5 paragraphs)",
        "Long (detailed explanation)",
    ],
)

# Prompt template
template = PromptTemplate(
    template="""
Please summarize the research paper titled "{paper_input}" with the following specifications:

Explanation Style: {style_input}
Explanation Length: {length_input}

1. Mathematical Details:
   - Include relevant mathematical equations if present in the paper.
   - Explain the mathematical concepts using simple, intuitive code snippets where applicable.

2. Analogies:
   - Use relatable analogies to simplify complex ideas.

If certain information is not available in the paper, respond with:
"Insufficient information available" instead of guessing.

Ensure the summary is clear, accurate, and aligned with the provided style and length.
""",
    input_variables=["paper_input", "style_input", "length_input"],
    validate_template=True,
)

# Fill the placeholders
prompt = template.invoke(
    {
        "paper_input": paper_input,
        "style_input": style_input,
        "length_input": length_input,
    }
)

# Generate summary
if st.button("Summarize"):

    with st.spinner("Generating summary..."):

        try:
            result = model.invoke(prompt)

            # Extract actual text from the response
            content = result.content

            if isinstance(content, str):
                answer = content

            elif isinstance(content, list):
                text_parts = []

                for block in content:
                    if isinstance(block, dict) and block.get("type") == "text":
                        text_parts.append(block.get("text", ""))

                    elif isinstance(block, str):
                        text_parts.append(block)

                answer = "\n\n".join(text_parts)

            else:
                answer = str(content)

        except Exception as e:
            st.error(f"Something went wrong: {e}")

        else:
            # Display clean Markdown response
            st.subheader("Research Paper Summary")
            st.markdown(answer)
