"""
Data Integration Module
Integrates AI model predictions with MongoDB storage
"""

import os
import json
from datetime import datetime
from typing import Dict, List, Any, Optional
import logging
from pathlib import Path

from src.mongodb_handler import MongoDBHandler, ShopAccessibilityData, AccessibilityFeatures, AccessibilityRating, ShopLocation
from inference import AccessibilityPredictor

logger = logging.getLogger(__name__)


class AccessibilityDataIntegrator:
    """Integrates AI predictions with MongoDB storage"""
    
    def __init__(self, model_path: str, mongodb_uri: str = None):
        """
        Initialize the data integrator
        
        Args:
            model_path: Path to trained model
            mongodb_uri: MongoDB connection string
        """
        self.predictor = AccessibilityPredictor(model_path)
        self.mongodb_handler = MongoDBHandler(mongodb_uri)
        
    def process_image_batch(self, image_paths: List[str], 
                          shop_info: Dict[str, Any]) -> List[Dict]:
        """
        Process a batch of images and store results in MongoDB
        
        Args:
            image_paths: List of image file paths
            shop_info: Shop information dictionary
            
        Returns:
            List of prediction results
        """
        results = []
        
        for image_path in image_paths:
            try:
                # Get AI predictions
                prediction = self.predictor.predict_single(image_path)
                
                # Create shop data object
                shop_data = self._create_shop_data(shop_info, prediction, [image_path])
                
                # Store in MongoDB
                success = self.mongodb_handler.insert_shop_data(shop_data)
                
                result = {
                    'image_path': image_path,
                    'shop_id': shop_data.shop_id,
                    'predictions': prediction,
                    'stored': success,
                    'timestamp': datetime.utcnow().isoformat()
                }
                
                results.append(result)
                
                if success:
                    logger.info(f"Successfully processed and stored {image_path}")
                else:
                    logger.error(f"Failed to store data for {image_path}")
                    
            except Exception as e:
                logger.error(f"Error processing {image_path}: {e}")
                results.append({
                    'image_path': image_path,
                    'error': str(e),
                    'stored': False
                })
        
        return results
    
    def process_directory(self, directory_path: str, 
                         shop_info_template: Dict[str, Any]) -> Dict[str, Any]:
        """
        Process all images in a directory
        
        Args:
            directory_path: Path to directory containing images
            shop_info_template: Template for shop information
            
        Returns:
            Processing summary
        """
        directory = Path(directory_path)
        image_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff'}
        
        # Find all image files
        image_files = []
        for ext in image_extensions:
            image_files.extend(directory.glob(f'*{ext}'))
            image_files.extend(directory.glob(f'*{ext.upper()}'))
        
        if not image_files:
            logger.warning(f"No image files found in {directory_path}")
            return {'error': 'No image files found'}
        
        # Process images in batches
        batch_size = 10
        all_results = []
        
        for i in range(0, len(image_files), batch_size):
            batch = image_files[i:i + batch_size]
            batch_paths = [str(img) for img in batch]
            
            # Create unique shop info for each batch
            batch_shop_info = shop_info_template.copy()
            batch_shop_info['shop_id'] = f"{shop_info_template.get('shop_id', 'shop')}_batch_{i//batch_size + 1}"
            
            batch_results = self.process_image_batch(batch_paths, batch_shop_info)
            all_results.extend(batch_results)
        
        # Generate summary
        successful = sum(1 for r in all_results if r.get('stored', False))
        failed = len(all_results) - successful
        
        summary = {
            'total_images': len(image_files),
            'successful': successful,
            'failed': failed,
            'success_rate': successful / len(image_files) if image_files else 0,
            'results': all_results,
            'timestamp': datetime.utcnow().isoformat()
        }
        
        logger.info(f"Processed {len(image_files)} images: {successful} successful, {failed} failed")
        
        return summary
    
    def _create_shop_data(self, shop_info: Dict[str, Any], 
                         prediction: Dict[str, Any], 
                         image_paths: List[str]) -> ShopAccessibilityData:
        """
        Create ShopAccessibilityData object from shop info and predictions
        
        Args:
            shop_info: Shop information
            prediction: AI prediction results
            image_paths: List of image paths
            
        Returns:
            ShopAccessibilityData object
        """
        # Extract predictions
        threshold_pred = prediction.get('threshold', {}).get('prediction', 'unknown')
        entrance_pred = prediction.get('entrance', {}).get('prediction', 'unknown')
        door_pred = prediction.get('door', {}).get('prediction', 'unknown')
        
        # Create location object
        location_data = shop_info.get('location', {})
        location = ShopLocation(
            address=location_data.get('address', ''),
            city=location_data.get('city', ''),
            state=location_data.get('state', ''),
            country=location_data.get('country', ''),
            postal_code=location_data.get('postal_code', ''),
            latitude=location_data.get('latitude'),
            longitude=location_data.get('longitude')
        )
        
        # Create accessibility features based on predictions
        features = AccessibilityFeatures()
        
        # Map predictions to features
        if entrance_pred == 'ramp':
            features.has_ramp = True
        if door_pred == 'automatic':
            features.has_automatic_door = True
        if threshold_pred == 'none':
            features.has_wide_entrance = True
        
        # Create rating based on predictions
        overall_rating = self._calculate_overall_rating(prediction)
        rating = AccessibilityRating(
            overall_rating=overall_rating,
            threshold_rating=self._map_threshold_to_rating(threshold_pred),
            entrance_rating=self._map_entrance_to_rating(entrance_pred),
            interior_rating=3.0,  # Default, can be updated later
            service_rating=3.0,   # Default, can be updated later
            user_feedback="AI-generated assessment",
            verified_by_staff=False,
            last_updated=datetime.utcnow()
        )
        
        # Create AI predictions dict
        ai_predictions = {
            'threshold_prediction': threshold_pred,
            'entrance_prediction': entrance_pred,
            'door_prediction': door_pred,
            'confidence_scores': {
                'threshold': prediction.get('threshold', {}).get('confidence', 0.0),
                'entrance': prediction.get('entrance', {}).get('confidence', 0.0),
                'door': prediction.get('door', {}).get('confidence', 0.0)
            },
            'model_version': '1.0',
            'prediction_timestamp': datetime.utcnow().isoformat()
        }
        
        # Create shop data object
        shop_data = ShopAccessibilityData(
            shop_id=shop_info.get('shop_id', f"shop_{datetime.utcnow().strftime('%Y%m%d_%H%M%S')}"),
            shop_name=shop_info.get('shop_name', 'Unknown Shop'),
            shop_type=shop_info.get('shop_type', 'unknown'),
            location=location,
            accessibility_features=features,
            accessibility_rating=rating,
            ai_predictions=ai_predictions,
            images=image_paths,
            verified=False,
            verified_by=None
        )
        
        return shop_data
    
    def _calculate_overall_rating(self, prediction: Dict[str, Any]) -> float:
        """Calculate overall rating based on predictions"""
        threshold_rating = self._map_threshold_to_rating(
            prediction.get('threshold', {}).get('prediction', 'unknown')
        )
        entrance_rating = self._map_entrance_to_rating(
            prediction.get('entrance', {}).get('prediction', 'unknown')
        )
        door_rating = self._map_door_to_rating(
            prediction.get('door', {}).get('prediction', 'unknown')
        )
        
        # Weighted average
        return (threshold_rating * 0.4 + entrance_rating * 0.4 + door_rating * 0.2)
    
    def _map_threshold_to_rating(self, threshold_pred: str) -> float:
        """Map threshold prediction to rating"""
        mapping = {
            'none': 5.0,
            'low': 3.0,
            'high': 1.0,
            'unknown': 2.5
        }
        return mapping.get(threshold_pred, 2.5)
    
    def _map_entrance_to_rating(self, entrance_pred: str) -> float:
        """Map entrance prediction to rating"""
        mapping = {
            'flat': 5.0,
            'ramp': 4.0,
            'stairs': 1.0,
            'unknown': 2.5
        }
        return mapping.get(entrance_pred, 2.5)
    
    def _map_door_to_rating(self, door_pred: str) -> float:
        """Map door prediction to rating"""
        mapping = {
            'automatic': 5.0,
            'manual': 3.0,
            'unknown': 3.0
        }
        return mapping.get(door_pred, 3.0)
    
    def update_shop_with_manual_verification(self, shop_id: str, 
                                           verification_data: Dict[str, Any]) -> bool:
        """
        Update shop data with manual verification
        
        Args:
            shop_id: Shop ID
            verification_data: Manual verification data
            
        Returns:
            Success status
        """
        try:
            # Get current shop data
            current_data = self.mongodb_handler.get_shop_by_id(shop_id)
            if not current_data:
                logger.error(f"Shop {shop_id} not found")
                return False
            
            # Update with verification data
            update_data = {
                'verified': True,
                'verified_by': verification_data.get('verified_by', 'manual'),
                'verified_at': datetime.utcnow(),
                'accessibility_features': verification_data.get('accessibility_features', {}),
                'accessibility_rating': verification_data.get('accessibility_rating', {}),
                'manual_verification_notes': verification_data.get('notes', '')
            }
            
            success = self.mongodb_handler.update_shop_data(shop_id, update_data)
            
            if success:
                logger.info(f"Updated shop {shop_id} with manual verification")
            else:
                logger.error(f"Failed to update shop {shop_id}")
            
            return success
            
        except Exception as e:
            logger.error(f"Error updating shop {shop_id}: {e}")
            return False
    
    def export_data(self, output_file: str, format: str = 'json') -> bool:
        """
        Export all shop data to file
        
        Args:
            output_file: Output file path
            format: Export format ('json' or 'csv')
            
        Returns:
            Success status
        """
        try:
            # Get all shop data
            all_shops = list(self.mongodb_handler.collection.find())
            
            if format.lower() == 'json':
                with open(output_file, 'w', encoding='utf-8') as f:
                    json.dump(all_shops, f, indent=2, default=str)
            
            elif format.lower() == 'csv':
                import pandas as pd
                
                # Flatten the data for CSV export
                flattened_data = []
                for shop in all_shops:
                    flat_shop = {
                        'shop_id': shop.get('shop_id', ''),
                        'shop_name': shop.get('shop_name', ''),
                        'shop_type': shop.get('shop_type', ''),
                        'address': shop.get('location', {}).get('address', ''),
                        'city': shop.get('location', {}).get('city', ''),
                        'state': shop.get('location', {}).get('state', ''),
                        'country': shop.get('location', {}).get('country', ''),
                        'overall_rating': shop.get('accessibility_rating', {}).get('overall_rating', 0),
                        'has_ramp': shop.get('accessibility_features', {}).get('has_ramp', False),
                        'has_automatic_door': shop.get('accessibility_features', {}).get('has_automatic_door', False),
                        'has_wide_entrance': shop.get('accessibility_features', {}).get('has_wide_entrance', False),
                        'verified': shop.get('verified', False),
                        'created_at': shop.get('created_at', ''),
                        'updated_at': shop.get('updated_at', '')
                    }
                    flattened_data.append(flat_shop)
                
                df = pd.DataFrame(flattened_data)
                df.to_csv(output_file, index=False)
            
            else:
                logger.error(f"Unsupported format: {format}")
                return False
            
            logger.info(f"Exported {len(all_shops)} shops to {output_file}")
            return True
            
        except Exception as e:
            logger.error(f"Error exporting data: {e}")
            return False
    
    def close(self):
        """Close connections"""
        self.mongodb_handler.close_connection()


# Example usage
if __name__ == "__main__":
    # Initialize integrator
    integrator = AccessibilityDataIntegrator(
        model_path="models/best_model_epoch_20.pth",
        mongodb_uri="mongodb://localhost:27017/"
    )
    
    # Example shop info
    shop_info = {
        'shop_id': 'test_shop_001',
        'shop_name': 'Test Accessible Restaurant',
        'shop_type': 'restaurant',
        'location': {
            'address': '123 Test Street',
            'city': 'Seoul',
            'state': 'Seoul',
            'country': 'South Korea',
            'postal_code': '12345',
            'latitude': 37.5665,
            'longitude': 126.9780
        }
    }
    
    # Process a single image
    image_paths = ['data/images/sample_000_flat_auto.jpg']
    results = integrator.process_image_batch(image_paths, shop_info)
    
    print(f"Processing results: {results}")
    
    # Export data
    integrator.export_data('exported_shop_data.json', 'json')
    
    # Close connections
    integrator.close()
