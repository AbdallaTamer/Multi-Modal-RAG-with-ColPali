import os
import base64
from io import BytesIO

# Inject Local Poppler Binary into Windows PATH so pdf2image can use it natively
poppler_path = os.path.join(os.path.dirname(__file__), "poppler", "poppler-24.08.0", "Library", "bin")
os.environ["PATH"] += os.pathsep + poppler_path

from PIL import Image
from byaldi import RAGMultiModalModel
from pdf2image import convert_from_path
from google import genai

class DocumentIndexer:
    """
    Handles Multi-modal Ingestion using ColPali paradigms.
    Treats PDF pages strictly as images (no traditional text extraction or chunking).
    """
    def __init__(self, model_name: str = "vidore/colpali-v1.2"):
        """
        Initializes the DocumentIndexer by loading the ColPali model via the Byaldi wrapper.
        """
        self.model_name = model_name
        import torch
        # Fallback to CPU if PyTorch wasn't installed with CUDA support
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        
        # Load the base model. This downloads the model weights from HuggingFace if not cached.
        self.rag = RAGMultiModalModel.from_pretrained(self.model_name, device=self.device)

    def index_pdf(self, pdf_path: str, index_name: str):
        """
        Processes a PDF document.
        Internally, Byaldi/ColPali renders each page as an image, passes it through a Vision Transformer (ViT),
        and projects the visual features into a shared ColBert-style latent space.
        There is ZERO text-extraction (OCR) involved in this chunking process.
        """
        print(f"Indexing PDF '{pdf_path}' into local index '{index_name}'...")
        self.rag.index(
            input_path=pdf_path,
            index_name=index_name,
            store_collection_with_index=True,
            overwrite=True
        )
        print(f"Successfully created and stored index: '{index_name}'")


class DocumentRetriever:
    """
    Handles vector-based retrieval using late-interaction (MaxSim) scoring to find 
    the most relevant page images for a given text query.
    """
    def __init__(self, index_name: str):
        """
        Loads the pre-computed ColPali visual index from disk.
        """
        import torch
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.rag = RAGMultiModalModel.from_index(index_name, device=self.device)

    def search(self, query: str, pdf_path: str, k: int = 3) -> list:
        """
        Performs the MaxSim search to find the top-K relevant page images for the query.
        Returns a list of dictionaries containing the source page number, confidence score, 
        and the PIL Image object (necessary for VLM consumption).
        """
        print(f"Searching index for Top-{k} pages matching query: '{query}'")
        results = self.rag.search(query, k=k)
        
        retrieved_pages = []
        for res in results:
            # We attempt to extract the base64 image data stored in the byaldi index directly.
            if hasattr(res, 'base64') and res.base64:
                try:
                    # Strip any potential data URI prefixes
                    base64_data = res.base64.split(",")[-1] if "," in res.base64 else res.base64
                    image_data = base64.b64decode(base64_data)
                    img = Image.open(BytesIO(image_data)).convert('RGB')
                except Exception as e:
                    print(f"Failed to load image from base64 string: {e}")
                    img = self._fallback_load_image(pdf_path, res.page_num)
            else:
                # If Byaldi didn't save the image payload, recreate the image using pdf2image
                img = self._fallback_load_image(pdf_path, res.page_num)

            retrieved_pages.append({
                "page_num": res.page_num,
                "score": res.score,
                "image": img
            })
            
        return retrieved_pages
    
    def _fallback_load_image(self, pdf_path: str, page_num: int) -> Image.Image:
        """Fallback method to extract an image directly from the PDF if base64 metadata lacks it."""
        # Note: res.page_num is 1-indexed. pdf2image uses 1-indexed page limits.
        images = convert_from_path(pdf_path, first_page=page_num, last_page=page_num)
        return images[0]


class AnswerGenerator:
    """
    Handles Generation (QA) by passing the user's text query AND the retrieved page images 
    to a powerful Vision-Language Model (VLM).
    """
    def __init__(self, api_key: str = None, model_name: str = "gemini-2.5-flash"):
        """
        Initializes the VLM client (Google Gemini in this implementation).
        Requires the GEMINI_API_KEY environment variable.
        """
        if api_key is None:
            # Fallback to the provided key
            api_key = os.environ.get("GEMINI_API_KEY", "")
            
        if not api_key:
            raise ValueError(
                "Gemini API key not provided. "
                "Set the 'GEMINI_API_KEY' environment variable before instantiating."
            )
            
        self.client = genai.Client(api_key=api_key)
        self.model_name = model_name

    def generate_answer(self, query: str, retrieved_pages: list) -> str:
        """
        Constructs a prompt ensuring the VLM ONLY uses the provided images to answer the query.
        Passes the text prompt and all extracted page images simultaneously to Gemini.
        Returns the VLM's string response.
        """
        prompt = (
            "You are an expert Multi-Modal AI answering questions exclusively based "
            "on the provided document pages. "
            "Please read the user's question and examine the attached page images carefully. "
            "Your answer must precisely reflect the visual and textual data in these exact images. "
            "If the provided pages do not contain the answer, explicitly state 'I cannot answer this based on the provided pages'.\n\n"
            f"User Question: {query}"
        )
        
        # We interleave text and images (as PIL objects) in the message chunk for Gemini
        contents = [prompt]
        for page_data in retrieved_pages:
            contents.append(page_data["image"])
            
        # Call the VLM via the new google-genai SDK
        response = self.client.models.generate_content(
            model=self.model_name,
            contents=contents
        )
        return response.text
