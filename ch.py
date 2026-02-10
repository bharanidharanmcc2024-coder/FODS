import fitz
import pytesseract
from PIL import Image
import io
import numpy as np
from sentence_transformers import SentenceTransformer
import faiss

class PDFQuestionAnswering:
    def __init__(self, pdf_path):
        self.pdf_path = pdf_path
        self.chunks = []
        print("Loading")
        self.embedding_model = SentenceTransformer('all-MiniLM-L6-v2')
        print("Processing PDF")
        self._process_pdf()
        self._create_index()
        print(f"Ready! Processed {len(self.chunks)} chunks\n")
    def _process_pdf(self):
        doc = fitz.open(self.pdf_path)
        for page_num in range(len(doc)):
            page = doc[page_num]
            text = page.get_text()
            if text.strip():
                lines = text.split('\n')
                chunk = ""
                for line in lines:
                    chunk += line + " "
                    if len(chunk) > 150:
                        if chunk.strip():
                            self.chunks.append({'content': chunk.strip(), 'page': page_num + 1})
                        chunk = ""
                if chunk.strip():
                    self.chunks.append({'content': chunk.strip(), 'page': page_num + 1})
            try:
                for img in page.get_images():
                    base_image = doc.extract_image(img[0])
                    image = Image.open(io.BytesIO(base_image["image"]))
                    ocr_text = pytesseract.image_to_string(image)
                    if ocr_text.strip():
                        self.chunks.append({'content': ocr_text.strip(), 'page': page_num + 1})
            except:
                pass
        doc.close()
    
    def _create_index(self):
        if not self.chunks:
            raise ValueError("No content extracted from PDF")
        contents = [chunk['content'] for chunk in self.chunks]
        self.embeddings = self.embedding_model.encode(contents, show_progress_bar=False)
        self.index = faiss.IndexFlatL2(self.embeddings.shape[1])
        self.index.add(np.array(self.embeddings).astype('float32'))
    def ask(self, question):
        question_embedding = self.embedding_model.encode([question])
        distances, indices = self.index.search(np.array(question_embedding).astype('float32'), 5)
        if distances[0][0] > 1.2:
            return {'answer': "No answer was found for that question.", 'method': 'not_found'}
        relevant_chunks = [self.chunks[i] for i in indices[0][:3]]
        context = '\n'.join([chunk['content'] for chunk in relevant_chunks])
        if context.strip():
            return {
                'answer': context[:500],
                'method': 'semantic_search',
                'pages': sorted(list(set([chunk['page'] for chunk in relevant_chunks])))
            }
        return {'answer': "No answer was found for that question.", 'method': 'not_found'}

def main():
    pdf_path = input("Enter PDF path: ").strip().strip('"').strip("'")
    try:
        qa_system = PDFQuestionAnswering(pdf_path)
        print("Ask questions about the PDF content")
        print("\nType 'quit' or 'exit' to stop")
        while True:
            question = input("\nQuestion: ").strip()
            
            if question.lower() in ['quit', 'exit', 'q']:
                print("\nGoodbye!")
                break
            
            if not question:
                continue
            
            result = qa_system.ask(question)
            print(f"ANSWER:")
            print(f"\n{result['answer']}")
            
            if 'pages' in result:
                print(f"\nSource: Page(s) {', '.join(map(str, result['pages']))}")
            
    except FileNotFoundError:
        print(f"\nError: PDF file not found at '{pdf_path}'")
        print("Please check the file path and try again.")
    except Exception as e:
        print(f"\nError: {e}")
        import traceback
        traceback.print_exc()
if __name__ == "__main__":
    main()