import os
import json
import pandas as pd
import numpy as np
from typing import List, Dict
import warnings
warnings.filterwarnings('ignore')

from dotenv import load_dotenv
load_dotenv()

#import lib
from sentence_transformers import SentenceTransformer
import faiss
from huggingface_hub import InferenceClient
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.docstore.document import Document

class MovieRAGSystem:
    def __init__(self, hf_token: str = None):
        print("Loading...")
        self.embedding_model = SentenceTransformer('all-MiniLM-L6-v2')
        self.embedding_dim = 384 
        
        self.index = None
        self.chunks = []
        self.metadata = []
        
        self.hf_token = hf_token or os.getenv('HF_TOKEN')
        
        if not self.hf_token:
            raise ValueError(
                "Could not find the huggingface token"
            )
        
        self.client = InferenceClient(token=self.hf_token)
        
        self.model_options = [
            "mistralai/Mixtral-8x7B-Instruct-v0.1", 
            "microsoft/Phi-3-mini-4k-instruct",                  
        ]
        self.model = self.model_options[0]
        
        print(f"Use model: {self.model}")
    
    def load_and_preprocess(self, csv_path: str, n_rows: int = 300):
        print(f"Loading dataset")
        try:
            df = pd.read_csv(csv_path, encoding='utf-8', nrows=n_rows)
        except UnicodeDecodeError:
            df = pd.read_csv(csv_path, encoding='latin-1', nrows=n_rows)

        required_cols = ['Title', 'Plot']
        if not all(col in df.columns for col in required_cols):
            raise ValueError("Required columns not found!")
        
        df = df[required_cols].dropna()
    
        df = df[df['Plot'].str.strip() != '']
        
        return df
    
    def chunk_documents(self, docs: List[str], titles: List[str]) -> tuple:
        print("Chunking documents")
        
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=300, 
            chunk_overlap=50, 
            length_function=lambda text: len(text.split()),
            separators=["\n\n", "\n", ". ", " ", ""] 
        )
        
        all_chunks = []
        all_metadata = []
        
        for title, doc in zip(titles, docs):

            langchain_doc = Document(page_content=doc, metadata={"title": title})
    
            chunks = text_splitter.split_documents([langchain_doc])
            
            for idx, chunk in enumerate(chunks):
                all_chunks.append(chunk.page_content)
                all_metadata.append({
                    'title': title,
                    'chunk_id': idx,
                    'text': chunk.page_content
                })
        
        return all_chunks, all_metadata
    
    def build_vector_store(self, df: pd.DataFrame):
        print("Building vector store...")
        
        docs = df['Plot'].tolist()
        titles = df['Title'].tolist()
        
        self.chunks, self.metadata = self.chunk_documents(docs, titles)
        embeddings = self.embedding_model.encode(
            self.chunks, 
            show_progress_bar=True,
            convert_to_numpy=True
        )
        
        self.index = faiss.IndexFlatL2(self.embedding_dim)
        self.index.add(embeddings.astype('float32'))
        
    
    def retrieve(self, query: str, top_k: int = 3) -> List[Dict]:

        query_embedding = self.embedding_model.encode([query], convert_to_numpy=True)
        
        distances, indices = self.index.search(query_embedding.astype('float32'), top_k)
        
        results = []
        for idx, distance in zip(indices[0], distances[0]):
            results.append({
                'text': self.chunks[idx],
                'title': self.metadata[idx]['title'],
                'distance': float(distance),
                'chunk_id': self.metadata[idx]['chunk_id']
            })
        
        return results

    def generate_answer(self, query: str, contexts: List[Dict]) -> Dict:
       
        context_str = "\n\n".join([
            f"Movie: {ctx['title']}\nPlot: {ctx['text']}"
            for ctx in contexts
        ])
        
        system_message = "Act as an movie expert assistant. Answer questions based ONLY on the provided movie plot contexts. Be concise and reference specific movie titles when relevant."
        
        user_message = f"""Movie Plot Contexts:{context_str}

        Question: {query}

        Please provide:
        1. A clear, concise answer (2-3 sentences maximum) based on the contexts above.
        2. A brief explanation of your reasoning - short explanation of how the answer was formed.

        Format your response as:
        ANSWER: [your answer here]
        REASONING: [your reasoning here]"""
        
        # Try chat_completion first
        answer = ""
        reasoning = ""
        
        try:
            messages = [
                {"role": "system", "content": system_message},
                {"role": "user", "content": user_message}
            ]
            
            response = self.client.chat_completion(
                messages=messages,
                model=self.model,
                max_tokens=400,
                temperature=0.7,
            )
            
            full_response = response.choices[0].message.content.strip()
            
            if "ANSWER:" in full_response and "REASONING:" in full_response:
                parts = full_response.split("REASONING:")
                answer = parts[0].replace("ANSWER:", "").strip()
                reasoning = parts[1].strip()
            else:
                answer = full_response
                movie_titles = list(set([ctx['title'] for ctx in contexts]))
                reasoning = f"Retrieved {len(contexts)} relevant plot chunks from {len(movie_titles)} movie(s): {', '.join(movie_titles[:3])}. Generated answer using {self.model.split('/')[-1]} LLM."
            
        except Exception as e:
            error_msg = str(e)
            
            try:
                prompt = f"""{system_message}

        {user_message}"""
                
                response = self.client.text_generation(
                    prompt,
                    model=self.model,
                    max_new_tokens=400,
                    temperature=0.7,
                    top_p=0.95,
                )
                
                full_response = response.strip()
                
                if "ANSWER:" in full_response and "REASONING:" in full_response:
                    parts = full_response.split("REASONING:")
                    answer = parts[0].replace("ANSWER:", "").strip()
                    reasoning = parts[1].strip()
                else:
                    answer = full_response
                    movie_titles = list(set([ctx['title'] for ctx in contexts]))
                    reasoning = f"Retrieved {len(contexts)} relevant plot chunks from {len(movie_titles)} movie(s): {', '.join(movie_titles[:3])}. Generated answer using {self.model.split('/')[-1]} LLM."
                
            except Exception as e2:
                error_msg2 = str(e2)
                answer = "Unable to generate answer."
                reasoning = "Failed to connect to LLM."
        
        return {
            "answer": answer,
            "contexts": [f"{ctx['title']}: {ctx['text'][:200]}..." for ctx in contexts],
            "reasoning": reasoning
        }
    
    def query(self, question: str, top_k: int = 3) -> Dict:
        print(f"Query: {question}")
        print("="*80)
        contexts = self.retrieve(question, top_k)
        print("Generating answer with LLM...")
        result = self.generate_answer(question, contexts)
        return result


def main():
   
    if not os.getenv('HF_TOKEN'):
        print("HF_TOKEN not found in environment!")
        return
    
    rag = MovieRAGSystem()

    csv_path = "wiki_movie_plots_deduped.csv"
    
    if not os.path.exists(csv_path):
        print(f"File doesnot exist in this path")
        return
    
    df = rag.load_and_preprocess(csv_path, n_rows=300)

    rag.build_vector_store(df)
    
    while True:
        user_query = input("\n🎬 Your question: ").strip()
        
        if user_query.lower() in ['quit', 'exit', 'q']:
            print("👋 Goodbye!")
            break
        
        if not user_query:
            continue
        
        try:
            result = rag.query(user_query, top_k=3)
            print("\n" + json.dumps(result, indent=2))
        except Exception as e:
            print(f"ERROR:\n{str(e)}")


if __name__ == "__main__":
    main()