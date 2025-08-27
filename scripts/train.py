#!/usr/bin/env python3
"""
Automated training script with validation gate
"""
import os
import sys
import json
import logging
import argparse
from datetime import datetime
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import accuracy_score
import requests

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class TrashDetectionTrainer:
    def __init__(self, config_path='config/train_config.json'):
        with open(config_path, 'r') as f:
            self.config = json.load(f)
        
        self.model = None
        self.train_ds = None
        self.val_ds = None
        self.test_ds = None
        
    def prepare_data(self):
        """Prepare training, validation, and test datasets"""
        logger.info("Preparing datasets...")
        
        # Load your data preparation code here
        # This should be adapted from your Colab code
        ANNOT_CSV = self.config['data']['annotation_file']
        BASE_IMG_DIR = self.config['data']['image_directory']
        
        df = pd.read_csv(ANNOT_CSV)
        
        # Create mapping for class IDs
        unique_cat_ids = sorted(df['cat_id'].unique())
        cat2label = {cid: i for i, cid in enumerate(unique_cat_ids)}
        num_classes = len(unique_cat_ids)
        
        # Prepare dataset entries (adapt from your existing code)
        entries = []
        for _, row in df.iterrows():
            img_path = os.path.join(BASE_IMG_DIR, row['img_file'])
            if not os.path.exists(img_path):
                continue
            entries.append({
                'path': img_path,
                'x': row['x'], 'y': row['y'],
                'w': row['width'], 'h': row['height'],
                'orig_w': row['img_width'], 'orig_h': row['img_height'],
                'label': cat2label[row['cat_id']]
            })
        
        # Create tf.data pipeline (adapt your existing preprocessing function)
        paths = [e['path'] for e in entries]
        bbox_data = [(e['x'], e['y'], e['w'], e['h'], e['orig_w'], e['orig_h']) for e in entries]
        labels = [e['label'] for e in entries]
        
        ds = tf.data.Dataset.from_tensor_slices((paths, bbox_data, labels))
        ds = ds.shuffle(len(entries)).map(self._preprocess, num_parallel_calls=tf.data.AUTOTUNE)
        ds = ds.batch(self.config['training']['batch_size']).prefetch(tf.data.AUTOTUNE)
        
        # Split data
        total_batches = len(list(ds))
        train_size = int(0.7 * total_batches)
        val_size = int(0.15 * total_batches)
        test_size = total_batches - train_size - val_size
        
        self.train_ds = ds.take(train_size)
        self.val_ds = ds.skip(train_size).take(val_size)
        self.test_ds = ds.skip(train_size + val_size)
        
        logger.info(f"Dataset prepared: {train_size} train, {val_size} val, {test_size} test batches")
        return num_classes
    
    @tf.function
    def _preprocess(self, path, bbox_data, label):
        """Preprocessing function for tf.data pipeline"""
        img = tf.io.read_file(path)
        img = tf.image.decode_jpeg(img, channels=3)
        img = tf.image.resize(img, [224, 224]) / 255.0
        
        x, y, w, h, orig_w, orig_h = tf.unstack(bbox_data)
        x = x / orig_w
        y = y / orig_h
        w = w / orig_w
        h = h / orig_h
        
        return img, ({'bbox': tf.stack([x, y, w, h]), 'class_out': label})
    
    def build_model(self, num_classes):
        """Build the trash detection model"""
        logger.info("Building model...")
        
        base = tf.keras.applications.MobileNetV2(
            include_top=False, 
            pooling='avg', 
            input_shape=(224, 224, 3)
        )
        
        inputs = tf.keras.Input(shape=(224, 224, 3))
        x = base(inputs, training=False)
        
        bbox = tf.keras.layers.Dense(128, activation='relu')(x)
        bbox = tf.keras.layers.Dense(4, name='bbox')(bbox)
        
        cls = tf.keras.layers.Dense(128, activation='relu')(x)
        cls = tf.keras.layers.Dense(num_classes, activation='softmax', name='class_out')(cls)
        
        model = tf.keras.Model(inputs, {'bbox': bbox, 'class_out': cls})
        
        model.compile(
            optimizer='adam',
            loss={'bbox': 'mse', 'class_out': 'sparse_categorical_crossentropy'},
            metrics={'bbox': 'mae', 'class_out': 'accuracy'}
        )
        
        self.model = model
        return model
    
    def train(self):
        """Train the model"""
        logger.info("Starting training...")
        
        callbacks = [
            tf.keras.callbacks.EarlyStopping(
                monitor='val_class_out_accuracy',
                patience=5,
                restore_best_weights=True
            ),
            tf.keras.callbacks.ReduceLROnPlateau(
                monitor='val_loss',
                factor=0.2,
                patience=3
            )
        ]
        
        history = self.model.fit(
            self.train_ds,
            validation_data=self.val_ds,
            epochs=self.config['training']['epochs'],
            callbacks=callbacks
        )
        
        return history
    
    def validate(self):
        """Validate the model and apply accuracy gate"""
        logger.info("Validating model...")
        
        # Evaluate on test set
        test_results = self.model.evaluate(self.test_ds, verbose=0)
        
        # Extract accuracy (assuming class_out_accuracy is at index 3)
        accuracy = test_results[3] if len(test_results) > 3 else 0.0
        
        logger.info(f"Test accuracy: {accuracy:.4f}")
        
        # Apply accuracy gate
        min_accuracy = self.config['validation']['min_accuracy']
        
        if accuracy >= min_accuracy:
            logger.info(f"✅ Accuracy gate passed: {accuracy:.4f} >= {min_accuracy}")
            return True, accuracy
        else:
            logger.warning(f"❌ Accuracy gate failed: {accuracy:.4f} < {min_accuracy}")
            return False, accuracy
    
    def save_model(self, version=None):
        """Save model in TensorFlow SavedModel format"""
        if version is None:
            version = int(datetime.now().timestamp())
        
        model_path = f"models/trash_detector/{version}"
        os.makedirs(model_path, exist_ok=True)
        
        self.model.save(model_path)
        logger.info(f"Model saved to: {model_path}")
        
        # Save metadata
        metadata = {
            'version': version,
            'timestamp': datetime.now().isoformat(),
            'accuracy': float(self.validate()[1])
        }
        
        with open(f"{model_path}/metadata.json", 'w') as f:
            json.dump(metadata, f, indent=2)
        
        return model_path, version
    
    async def notify_deployment(self, success, accuracy, version):
        """Send notification about deployment status"""
        webhook_url = self.config.get('notifications', {}).get('webhook_url')
        
        if webhook_url:
            message = {
                'text': f"🤖 Trash Detection Model Update\n"
                       f"Version: {version}\n"
                       f"Accuracy: {accuracy:.4f}\n"
                       f"Status: {'✅ Deployed' if success else '❌ Rejected'}"
            }
            
            try:
                async with httpx.AsyncClient() as client:
                    await client.post(webhook_url, json=message, timeout=10)
            except Exception as e:
                logger.warning(f"Failed to send notification: {e}")

async def main():
    parser = argparse.ArgumentParser(description='Train trash detection model')
    parser.add_argument('--config', default='config/train_config.json',
                       help='Training configuration file')
    args = parser.parse_args()
    
    trainer = TrashDetectionTrainer(args.config)
    
    try:
        # Prepare data
        num_classes = trainer.prepare_data()
        
        # Build and train model
        trainer.build_model(num_classes)
        history = trainer.train()
        
        # Validate with accuracy gate
        passed, accuracy = trainer.validate()
        
        if passed:
            # Save and promote model
            model_path, version = trainer.save_model()
            await trainer.notify_deployment(True, accuracy, version)
            
            logger.info("🎉 Model training completed successfully and promoted to production!")
            return 0
        else:
            await trainer.notify_deployment(False, accuracy, "N/A")
            logger.warning("Model did not meet accuracy requirements. Not promoting to production.")
            return 1
            
    except Exception as e:
        logger.error(f"Training failed: {str(e)}")
        return 1

if __name__ == '__main__':
    import asyncio
    sys.exit(asyncio.run(main()))
