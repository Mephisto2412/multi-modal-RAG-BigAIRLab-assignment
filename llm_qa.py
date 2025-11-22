import os
import config
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate
from tenacity import retry, stop_after_attempt, wait_exponential, retry_if_exception_type
from google.api_core.exceptions import ResourceExhausted

class GeminiQA:
    def __init__(self, api_key):
        if not api_key:
            raise ValueError("API Key Required")
            
        self.llm = ChatGoogleGenerativeAI(
            model=config.LLM_MODEL,
            google_api_key=api_key,
            temperature=0.1,
            convert_system_message_to_human=True
        )

    @retry(
        retry=retry_if_exception_type(ResourceExhausted),
        wait=wait_exponential(multiplier=2, min=4, max=30),
        stop=stop_after_attempt(3),
        reraise=True
    )
    def invoke_chain(self, chain, inputs):
        return chain.invoke(inputs)

    def contextualize_query(self, query, chat_history):
        if not chat_history:
            return query, "ORIGINAL"

        history_text = ""
        for msg in chat_history[-6:]: 
            role = msg['role'].upper()
            content = msg['content']
            history_text += f"{role}: {content}\n"

        prompt = ChatPromptTemplate.from_template("""
        You are a Data Logic Router. 
        INPUT: Conversation History + Current User Query.
        TASK: Determine if the Current Query implies context from the History.
        
        LOGIC:
        1. IF query contains pronouns (it, they, that) OR assumes prior topic -> REWRITE as standalone query containing full context.
        2. IF query is unrelated to history -> OUTPUT query exactly as is.
        
        HISTORY:
        {history}
        
        CURRENT QUERY: {question}
        
        OUTPUT (String only):
        """)
        
        chain = prompt | self.llm
        try:
            new_query = self.invoke_chain(chain, {"history": history_text, "question": query}).content.strip()
            return new_query, "REWRITTEN"
        except:
            return query, "ORIGINAL"

    def generate_answer(self, query, search_results, chat_history):
        
        #  Contextualize
        final_query, _ = self.contextualize_query(query, chat_history)
        
        # Serialize Context
        context_parts = []
        for res in search_results:
            meta = res['metadata']
            content = res['content']
            source_id = meta.get('source', 'Unknown')
            page = meta.get('page', '?')
            
            if meta['type'] == 'image':
                context_parts.append(f"[[SOURCE: IMAGE, PAGE: {page}]]\nVISUAL DESCRIPTION: {content}")
            elif "{" in content and "}" in content: 
                context_parts.append(f"[[SOURCE: TABLE (JSON), PAGE: {page}]]\nDATA: {content}")
            else:
                context_parts.append(f"[[SOURCE: TEXT, PAGE: {page}]]\nCONTENT: {content}")

        context_text = "\n\n".join(context_parts)
        
        # Q/A ANALYSIS PROMPT
        prompt_template = ChatPromptTemplate.from_template("""
        You are a Senior Data Analyst. Your mandate is to provide rigorous, evidence-based intelligence based strictly on the provided raw data.
        
        ### INPUT DATA STREAMS
        1. **JSON Tables:** High-precision structured data. Parse rows/columns exactly. Do not hallucinate values not present in the keys.
        2. **Visual Descriptions:** Textual representations of charts/graphs. Use these to identify trends, peaks, troughs, and directional movements.
        3. **Text Segments:** Narrative context and qualitative assessments.

        ### OPERATIONAL GUIDELINES
        - **Synthesis:** actively cross-reference the data streams. If a JSON table provides exact figures for a trend mentioned in the Text, prioritize the JSON figures.
        - **Precision:** When citing statistics, include the exact value and unit (e.g., "50.4%" instead of "about half").
        - **Attribution:** If a specific figure comes from a table or image, explicitly mention it (e.g., "As seen in the Q3 Performance Table...").
        - **Gaps:** If the data provided is insufficient to answer the query definitively, state "The available documents do not contain specific data regarding [X]," rather than speculating.
        - **Tone:** Objective, analytical, and professional. Avoid conversational filler.
        - Reference data as "as per the document" instead of terms like "provided data stream".
        - Provide the same SOURCE just once even if referenced multiple times. If SOURCE changes, mention the new SOURCE.
                                                           
        ### SOURCE CONTEXT
        {context}
        
        ### USER QUERY
        {question}
        
        ### ANALYTICAL RESPONSE
        """)
        
        chain = prompt_template | self.llm
        
        try:
            response = self.invoke_chain(chain, {
                "context": context_text,
                "question": final_query
            })
            answer_text = response.content
        except Exception as e:
            answer_text = f"Analytical Engine Error: {str(e)}"

        return {
            'answer': answer_text,
            'rewritten_query': final_query
        }