from fastapi import FastAPI, HTTPException, Depends, status, BackgroundTasks, Request
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
import httpx
import numpy as np
import base64
import io
from PIL import Image
import time
import logging
from typing import Optional, Dict, Any
import jwt
import os
from prometheus_client import Counter, Histogram, generate_latest, CONTENT_TYPE_LATEST
from datetime import datetime, timedelta
import asyncio
from contextlib import asynccontextmanager
from fastapi import Body


# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# Metrics
REQUEST_COUNT = Counter('api_requests_total', 'Total API requests', ['method', 'endpoint', 'status'])
REQUEST_DURATION = Histogram('api_request_duration_seconds', 'Request duration')
MODEL_PREDICTIONS = Counter('model_predictions_total', 'Total model predictions', ['class'])

# Configuration
TF_SERVING_URL = os.getenv('TF_SERVING_URL', 'http://localhost:8501')
SECRET_KEY = os.getenv('SECRET_KEY', 'your-secret-key')
MODEL_NAME = os.getenv('MODEL_NAME', 'trash_detector')

# Class mapping (update with your actual classes)
CLASS_NAMES = [
    'Aluminium foil', 'Battery', 'Aluminium blister pack', 'Carded blister pack',
    'Other plastic bottle', 'Clear plastic bottle', 'Glass bottle', 'Plastic bottle cap',
    'Metal bottle cap', 'Broken glass', 'Food Can', 'Aerosol', 'Drink can', 'Toilet tube',
    'Other carton', 'Egg carton', 'Drink carton', 'Corrugated carton', 'Meal carton',
    'Pizza box', 'Cigarette', 'Paper cup', 'Disposable plastic cup', 'Foam cup',
    'Glass cup', 'Other plastic cup', 'Food waste', 'Glass jar', 'Plastic lid',
    'Metal lid', 'Other plastic', 'Magazine paper', 'Tissues', 'Wrapping paper',
    'Normal paper', 'Paper bag', 'Plastified paper bag', 'Plastic film',
    'Six pack rings', 'Garbage bag', 'Other plastic wrapper', 'Single-use carrier bag',
    'Polypropylene bag', 'Crisp packet', 'Spread tub', 'Tupperware', 'Disposable food container',
    'Foam food container', 'Other plastic container', 'Plastic glooves', 'Plastic utensils',
    'Pop tab', 'Rope & strings', 'Scrap metal', 'Shoe', 'Squeezable tube',
    'Plastic straw', 'Paper straw', 'Styrofoam piece', 'Unlabeled litter', 'Cigarette butt'
]

# Pydantic Models
class PredictionRequest(BaseModel):
    image: str = Field(..., description="Base64 encoded image")

class BoundingBox(BaseModel):
    x: float
    y: float
    width: float
    height: float

class PredictionResponse(BaseModel):
    predicted_class: str
    confidence: float
    bounding_box: BoundingBox
    timestamp: float

class LoginRequest(BaseModel):
    username: str
    password: str

class LoginResponse(BaseModel):
    token: str
    token_type: str = "bearer"
    expires_in: int = 3600

class HealthResponse(BaseModel):
    status: str
    timestamp: float
    tf_serving_status: Optional[str] = None

# Global HTTP client for async requests
@asynccontextmanager
async def lifespan(app: FastAPI):
    # Startup
    app.state.http_client = httpx.AsyncClient(timeout=30.0)
    yield
    # Shutdown
    await app.state.http_client.aclose()

# Initialize FastAPI app
app = FastAPI(
    title="Trash Detection API",
    description="MLOps-enabled trash detection service using TensorFlow Serving",
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
    lifespan=lifespan
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # to be configured
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Security
security = HTTPBearer(auto_error=False)

# Authentication Dependencies
async def verify_token(credentials: HTTPAuthorizationCredentials = Depends(security)) -> str:
    """Verify JWT token and return user ID"""
    if not credentials:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="No token provided",
            headers={"WWW-Authenticate": "Bearer"}
        )
    
    try:
        payload = jwt.decode(credentials.credentials, SECRET_KEY, algorithms=['HS256'])
        user_id = payload.get('user_id')
        if not user_id:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Invalid token payload"
            )
        return user_id
    except jwt.ExpiredSignatureError:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Token expired",
            headers={"WWW-Authenticate": "Bearer"}
        )
    except jwt.InvalidTokenError:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid token",
            headers={"WWW-Authenticate": "Bearer"}
        )

# Helper Functions
async def preprocess_image(image_data: str, target_size: tuple = (224, 224)) -> np.ndarray:
    """Preprocess image for model inference - async version"""
    try:
        # Decode base64 image
        image_bytes = base64.b64decode(image_data)
        image = Image.open(io.BytesIO(image_bytes))
        
        # Convert to RGB if necessary
        if image.mode != 'RGB':
            image = image.convert('RGB')
        
        # Resize and normalize
        image = image.resize(target_size)
        image_array = np.array(image, dtype=np.float32) / 255.0
        image_array = np.expand_dims(image_array, axis=0)
        
        return image_array
    except Exception as e:
        raise ValueError(f"Error processing image: {str(e)}")

# Middleware for metrics
@app.middleware("http")
async def metrics_middleware(request: Request, call_next):
    start_time = time.time()
    
    response = await call_next(request)
    
    process_time = time.time() - start_time
    REQUEST_DURATION.observe(process_time)
    REQUEST_COUNT.labels(
        method=request.method,
        endpoint=request.url.path,
        status=response.status_code
    ).inc()
    
    return response

# API Endpoints
@app.get("/health", response_model=HealthResponse)
async def health_check():
    """Health check endpoint"""
    try:
        # Check TensorFlow Serving health
        async with httpx.AsyncClient() as client:

            response = await client.get(f"{TF_SERVING_URL}/v1/models/{MODEL_NAME}/metadata")
            
        if response.status_code == 200:
            return HealthResponse(
                status="healthy",
                timestamp=time.time(),
                tf_serving_status="available"
            )
        else:
            return HealthResponse(
                status="degraded",
                timestamp=time.time(),
                tf_serving_status="unavailable"
            )
    except Exception as e:
        logger.error(f"Health check failed: {str(e)}")
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"Service unhealthy: {str(e)}"
        )

@app.post("/predict", response_model=PredictionResponse)
async def predict(
    request: PredictionRequest,
    user_id: str = Depends(verify_token)
):
    """Make predictions on uploaded images"""
    try:
        # Preprocess image
        image_array = await preprocess_image(request.image)
        
        # Prepare request for TensorFlow Serving
        tf_request = {"instances": image_array.tolist()}
        print(f"{TF_SERVING_URL}/v1/models/{MODEL_NAME}:predict")

        # Make async prediction
        async with httpx.AsyncClient() as client:
            response = await client.post(
                f"{TF_SERVING_URL}/v1/models/{MODEL_NAME}:predict",
                json=tf_request,
                timeout=10.0
            )
        
        if response.status_code != 200:
            logger.error(f"TF Serving error: {response.status_code} - {response.text}")
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail="Prediction service unavailable"
            )
        
        result = response.json()
        print("prediction output", result)
        predictions = result["predictions"][0]
        
        # ✅ Updated keys
        bbox_pred = predictions["output_0"]     # 4 values
        class_pred = predictions["output_1"]    # list of probabilities
        
        # Get predicted class
        predicted_class_idx = int(np.argmax(class_pred))
        predicted_class = (
            CLASS_NAMES[predicted_class_idx] 
            if predicted_class_idx < len(CLASS_NAMES) 
            else "Unknown"
        )
        confidence = float(np.max(class_pred))
        
        # Update metrics
        MODEL_PREDICTIONS.labels(**{"class": predicted_class}).inc() 
        
        return PredictionResponse(
            predicted_class=predicted_class,
            confidence=confidence,
            bounding_box=BoundingBox(
                x=float(bbox_pred[0]),
                y=float(bbox_pred[1]),
                width=float(bbox_pred[2]),
                height=float(bbox_pred[3])
            ),
            timestamp=time.time()
        )
        
    except ValueError as e:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(e)
        )
    except Exception as e:
        logger.error(f"Prediction error: {str(e)}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Internal server error"
        )

@app.post("/login", response_model=LoginResponse)
async def login(request: LoginRequest):
    """Authenticate user and return JWT token"""
    # Simple validation (replace with proper authentication)
    if request.username == 'admin' and request.password == 'password':
        # Create JWT token
        token_data = {
            'user_id': request.username,
            'exp': datetime.utcnow() + timedelta(hours=1)
        }
        token = jwt.encode(token_data, SECRET_KEY, algorithm='HS256')
        
        return LoginResponse(token=token)
    else:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid credentials"
        )

@app.get("/metrics")
async def metrics():
    """Prometheus metrics endpoint"""
    from fastapi.responses import PlainTextResponse
    return PlainTextResponse(
        generate_latest(),
        media_type=CONTENT_TYPE_LATEST
    )

# Batch prediction endpoint for better throughput
@app.post("/predict/batch")
async def batch_predict(
    images: list[str] = Body(..., description="List of base64 encoded images"),
    user_id: str = Depends(verify_token)
):
    """Process multiple images in parallel"""
    try:
        # Process images concurrently
        tasks = [preprocess_image(img) for img in images]
        processed_images = await asyncio.gather(*tasks)
        
        # Batch inference
        batch_array = np.vstack(processed_images)
        tf_request = {
            "instances": batch_array.tolist()
        }
        
        async with httpx.AsyncClient() as client:
            response = await client.post(
                f"{TF_SERVING_URL}/v1/models/{MODEL_NAME}:predict",
                json=tf_request,
                timeout=30.0
            )
        
        if response.status_code != 200:
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail="Batch prediction failed"
            )
        
        result = response.json()
        predictions = result['predictions']
        
        # Process results
        results = []
        for pred in predictions:
            bbox_pred = pred['bbox']
            class_pred = pred['class_out']
            
            predicted_class_idx = np.argmax(class_pred)
            predicted_class = CLASS_NAMES[predicted_class_idx] if predicted_class_idx < len(CLASS_NAMES) else "Unknown"
            confidence = float(np.max(class_pred))
            
            MODEL_PREDICTIONS.labels(**{"class": predicted_class}).inc() 
            
            results.append(PredictionResponse(
                predicted_class=predicted_class,
                confidence=confidence,
                bounding_box=BoundingBox(
                    x=float(bbox_pred[0]),
                    y=float(bbox_pred[1]),
                    width=float(bbox_pred[2]),
                    height=float(bbox_pred[3])
                ),
                timestamp=time.time()
            ))
        
        return results
        
    except Exception as e:
        logger.error(f"Batch prediction error: {str(e)}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Batch prediction failed"
        )

# Model information endpoint
@app.get("/model/info")
async def model_info(user_id: str = Depends(verify_token)):
    """Get model information and metadata"""
    try:
        async with httpx.AsyncClient() as client:
            response = await client.get(f"{TF_SERVING_URL}/v1/models/{MODEL_NAME}/metadata")
        
        if response.status_code == 200:
            tf_metadata = response.json()
            return {
                "model_name": MODEL_NAME,
                "classes": CLASS_NAMES,
                "num_classes": len(CLASS_NAMES),
                "tf_serving_metadata": tf_metadata,
                "api_version": "1.0.0"
            }
        else:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Model metadata unavailable"
            )
    except Exception as e:
        logger.error(f"Model info error: {str(e)}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to retrieve model information"
        )

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "app:app",
        host="0.0.0.0",
        port=8000,
        reload=False,
        workers=1,
        log_level="info"
    )
