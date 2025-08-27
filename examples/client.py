#!/usr/bin/env python3
"""
Example client for the Trash Detection API
"""

import asyncio
import httpx
import base64
import json
from pathlib import Path
import argparse

class TrashDetectionClient:
    def __init__(self, base_url="http://localhost:8000"):
        self.base_url = base_url
        self.token = None
    
    async def login(self, username="admin", password="password"):
        """Authenticate and get token"""
        async with httpx.AsyncClient() as client:
            response = await client.post(f"{self.base_url}/login", json={
                "username": username,
                "password": password
            })
            
            if response.status_code == 200:
                data = response.json()
                self.token = data["token"]
                print("✅ Successfully authenticated")
                return True
            else:
                print(f"❌ Authentication failed: {response.json()}")
                return False
    
    def _get_headers(self):
        """Get headers with authentication"""
        if not self.token:
            raise ValueError("Not authenticated. Call login() first.")
        return {"Authorization": f"Bearer {self.token}"}
    
    async def predict_image(self, image_path):
        """Predict trash type from image file"""
        # Read and encode image
        with open(image_path, "rb") as f:
            image_data = base64.b64encode(f.read()).decode('utf-8')
        
        async with httpx.AsyncClient() as client:
            response = await client.post(
                f"{self.base_url}/predict",
                json={"image": image_data},
                headers=self._get_headers(),
                timeout=30.0
            )
            
            if response.status_code == 200:
                return response.json()
            else:
                raise Exception(f"Prediction failed: {response.json()}")
    
    async def predict_batch(self, image_paths):
        """Predict multiple images at once"""
        # Encode all images
        encoded_images = []
        for image_path in image_paths:
            with open(image_path, "rb") as f:
                image_data = base64.b64encode(f.read()).decode('utf-8')
                encoded_images.append(image_data)
        
        async with httpx.AsyncClient() as client:
            response = await client.post(
                f"{self.base_url}/predict/batch",
                json=encoded_images,
                headers=self._get_headers(),
                timeout=60.0
            )
            
            if response.status_code == 200:
                return response.json()
            else:
                raise Exception(f"Batch prediction failed: {response.json()}")
    
    async def get_model_info(self):
        """Get model information"""
        async with httpx.AsyncClient() as client:
            response = await client.get(
                f"{self.base_url}/model/info",
                headers=self._get_headers()
            )
            
            if response.status_code == 200:
                return response.json()
            else:
                raise Exception(f"Failed to get model info: {response.json()}")
    
    async def health_check(self):
        """Check API health"""
        async with httpx.AsyncClient() as client:
            response = await client.get(f"{self.base_url}/health")
            return response.json()

async def main():
    parser = argparse.ArgumentParser(description="Trash Detection API Client")
    parser.add_argument("--image", help="Path to image file")
    parser.add_argument("--batch", nargs="+", help="Paths to multiple image files")
    parser.add_argument("--info", action="store_true", help="Get model information")
    parser.add_argument("--health", action="store_true", help="Check API health")
    parser.add_argument("--url", default="http://localhost:8000", help="API base URL")
    args = parser.parse_args()
    
    client = TrashDetectionClient(args.url)
    
    # Health check (no auth required)
    if args.health:
        health = await client.health_check()
        print(f"API Health: {json.dumps(health, indent=2)}")
        return
    
    # Authenticate for other operations
    if not await client.login():
        return
    
    try:
        # Single image prediction
        if args.image:
            print(f"Predicting trash type for: {args.image}")
            result = await client.predict_image(args.image)
            print(f"Result: {json.dumps(result, indent=2)}")
        
        # Batch prediction
        elif args.batch:
            print(f"Batch prediction for {len(args.batch)} images")
            results = await client.predict_batch(args.batch)
            for i, result in enumerate(results):
                print(f"Image {i+1}: {result['predicted_class']} "
                      f"(confidence: {result['confidence']:.2f})")
        
        # Model info
        elif args.info:
            info = await client.get_model_info()
            print(f"Model Info: {json.dumps(info, indent=2)}")
        
        else:
            print("Please specify --image, --batch, --info, or --health")
    
    except Exception as e:
        print(f"Error: {e}")

if __name__ == "__main__":
    asyncio.run(main())
