"""
MongoDB Data Handler for Accessibility Shop Data
Handles CRUD operations for shop accessibility information
"""

import os
from datetime import datetime
from typing import Dict, List, Optional, Any
from pymongo import MongoClient, ASCENDING, DESCENDING
from pymongo.errors import ConnectionFailure, DuplicateKeyError
import logging
from dataclasses import dataclass, asdict
import json

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@dataclass
class AccessibilityFeatures:
    """Accessibility features of a shop"""
    has_ramp: bool = False
    has_elevator: bool = False
    has_automatic_door: bool = False
    has_wide_entrance: bool = False
    has_accessible_parking: bool = False
    has_accessible_restroom: bool = False
    has_braille_menu: bool = False
    has_audio_menu: bool = False
    has_wheelchair_accessible_seating: bool = False
    has_service_animal_friendly: bool = False


@dataclass
class ShopLocation:
    """Shop location information"""
    address: str
    city: str
    state: str
    country: str
    postal_code: str
    latitude: Optional[float] = None
    longitude: Optional[float] = None


@dataclass
class AccessibilityRating:
    """Accessibility rating and feedback"""
    overall_rating: float  # 1-5 scale
    threshold_rating: float  # 1-5 scale
    entrance_rating: float  # 1-5 scale
    interior_rating: float  # 1-5 scale
    service_rating: float  # 1-5 scale
    user_feedback: Optional[str] = None
    verified_by_staff: bool = False
    last_updated: datetime = None


@dataclass
class ShopAccessibilityData:
    """Complete shop accessibility data model"""
    shop_id: str
    shop_name: str
    shop_type: str  # restaurant, cafe, retail, etc.
    location: ShopLocation
    accessibility_features: AccessibilityFeatures
    accessibility_rating: AccessibilityRating
    ai_predictions: Dict[str, Any]  # Model predictions
    images: List[str]  # URLs or paths to images
    created_at: datetime = None
    updated_at: datetime = None
    verified: bool = False
    verified_by: Optional[str] = None


class MongoDBHandler:
    """MongoDB handler for accessibility data"""
    
    def __init__(self, connection_string: str = None, database_name: str = "accessibility_db"):
        """
        Initialize MongoDB connection
        
        Args:
            connection_string: MongoDB connection string
            database_name: Name of the database
        """
        self.connection_string = connection_string or os.getenv(
            'MONGODB_URI', 
            'mongodb://localhost:27017/'
        )
        self.database_name = database_name
        self.client = None
        self.db = None
        self.collection = None
        
        self._connect()
    
    def _connect(self):
        """Establish connection to MongoDB"""
        try:
            self.client = MongoClient(self.connection_string)
            # Test connection
            self.client.admin.command('ping')
            self.db = self.client[self.database_name]
            self.collection = self.db['shop_accessibility']
            
            # Create indexes for better performance
            self._create_indexes()
            
            logger.info(f"Connected to MongoDB: {self.database_name}")
            
        except ConnectionFailure as e:
            logger.error(f"Failed to connect to MongoDB: {e}")
            raise
    
    def _create_indexes(self):
        """Create database indexes for better performance"""
        try:
            # Create indexes
            self.collection.create_index([("shop_id", ASCENDING)], unique=True)
            self.collection.create_index([("location.city", ASCENDING)])
            self.collection.create_index([("location.state", ASCENDING)])
            self.collection.create_index([("shop_type", ASCENDING)])
            self.collection.create_index([("accessibility_rating.overall_rating", DESCENDING)])
            self.collection.create_index([("verified", ASCENDING)])
            self.collection.create_index([("created_at", DESCENDING)])
            
            # Geospatial index for location queries
            self.collection.create_index([
                ("location.latitude", ASCENDING),
                ("location.longitude", ASCENDING)
            ])
            
            logger.info("Database indexes created successfully")
            
        except Exception as e:
            logger.warning(f"Failed to create indexes: {e}")
    
    def insert_shop_data(self, shop_data: ShopAccessibilityData) -> bool:
        """
        Insert new shop accessibility data
        
        Args:
            shop_data: ShopAccessibilityData object
            
        Returns:
            bool: True if successful, False otherwise
        """
        try:
            # Convert dataclass to dict
            data_dict = asdict(shop_data)
            
            # Add timestamps
            now = datetime.utcnow()
            data_dict['created_at'] = now
            data_dict['updated_at'] = now
            
            # Insert document
            result = self.collection.insert_one(data_dict)
            
            if result.inserted_id:
                logger.info(f"Inserted shop data for {shop_data.shop_name} (ID: {result.inserted_id})")
                return True
            else:
                logger.error("Failed to insert shop data")
                return False
                
        except DuplicateKeyError:
            logger.error(f"Shop with ID {shop_data.shop_id} already exists")
            return False
        except Exception as e:
            logger.error(f"Error inserting shop data: {e}")
            return False
    
    def get_shop_by_id(self, shop_id: str) -> Optional[Dict]:
        """
        Get shop data by ID
        
        Args:
            shop_id: Shop ID
            
        Returns:
            Dict or None
        """
        try:
            result = self.collection.find_one({"shop_id": shop_id})
            return result
        except Exception as e:
            logger.error(f"Error getting shop by ID: {e}")
            return None
    
    def get_shops_by_location(self, city: str = None, state: str = None, 
                            country: str = None) -> List[Dict]:
        """
        Get shops by location
        
        Args:
            city: City name
            state: State name
            country: Country name
            
        Returns:
            List of shop data
        """
        try:
            query = {}
            if city:
                query["location.city"] = {"$regex": city, "$options": "i"}
            if state:
                query["location.state"] = {"$regex": state, "$options": "i"}
            if country:
                query["location.country"] = {"$regex": country, "$options": "i"}
            
            results = list(self.collection.find(query))
            return results
            
        except Exception as e:
            logger.error(f"Error getting shops by location: {e}")
            return []
    
    def get_shops_by_rating(self, min_rating: float = 0.0, 
                          max_rating: float = 5.0) -> List[Dict]:
        """
        Get shops by accessibility rating
        
        Args:
            min_rating: Minimum rating
            max_rating: Maximum rating
            
        Returns:
            List of shop data
        """
        try:
            query = {
                "accessibility_rating.overall_rating": {
                    "$gte": min_rating,
                    "$lte": max_rating
                }
            }
            
            results = list(self.collection.find(query).sort(
                "accessibility_rating.overall_rating", DESCENDING
            ))
            return results
            
        except Exception as e:
            logger.error(f"Error getting shops by rating: {e}")
            return []
    
    def get_shops_by_features(self, features: List[str]) -> List[Dict]:
        """
        Get shops that have specific accessibility features
        
        Args:
            features: List of feature names
            
        Returns:
            List of shop data
        """
        try:
            query = {}
            for feature in features:
                query[f"accessibility_features.{feature}"] = True
            
            results = list(self.collection.find(query))
            return results
            
        except Exception as e:
            logger.error(f"Error getting shops by features: {e}")
            return []
    
    def get_nearby_shops(self, latitude: float, longitude: float, 
                        max_distance_km: float = 5.0) -> List[Dict]:
        """
        Get shops within a certain distance
        
        Args:
            latitude: Latitude
            longitude: Longitude
            max_distance_km: Maximum distance in kilometers
            
        Returns:
            List of shop data
        """
        try:
            query = {
                "location.latitude": {"$exists": True},
                "location.longitude": {"$exists": True},
                "location": {
                    "$near": {
                        "$geometry": {
                            "type": "Point",
                            "coordinates": [longitude, latitude]
                        },
                        "$maxDistance": max_distance_km * 1000  # Convert to meters
                    }
                }
            }
            
            results = list(self.collection.find(query))
            return results
            
        except Exception as e:
            logger.error(f"Error getting nearby shops: {e}")
            return []
    
    def update_shop_data(self, shop_id: str, update_data: Dict) -> bool:
        """
        Update shop data
        
        Args:
            shop_id: Shop ID
            update_data: Data to update
            
        Returns:
            bool: True if successful, False otherwise
        """
        try:
            # Add update timestamp
            update_data['updated_at'] = datetime.utcnow()
            
            result = self.collection.update_one(
                {"shop_id": shop_id},
                {"$set": update_data}
            )
            
            if result.modified_count > 0:
                logger.info(f"Updated shop data for {shop_id}")
                return True
            else:
                logger.warning(f"No shop found with ID {shop_id}")
                return False
                
        except Exception as e:
            logger.error(f"Error updating shop data: {e}")
            return False
    
    def delete_shop_data(self, shop_id: str) -> bool:
        """
        Delete shop data
        
        Args:
            shop_id: Shop ID
            
        Returns:
            bool: True if successful, False otherwise
        """
        try:
            result = self.collection.delete_one({"shop_id": shop_id})
            
            if result.deleted_count > 0:
                logger.info(f"Deleted shop data for {shop_id}")
                return True
            else:
                logger.warning(f"No shop found with ID {shop_id}")
                return False
                
        except Exception as e:
            logger.error(f"Error deleting shop data: {e}")
            return False
    
    def get_statistics(self) -> Dict:
        """
        Get database statistics
        
        Returns:
            Dict with statistics
        """
        try:
            total_shops = self.collection.count_documents({})
            verified_shops = self.collection.count_documents({"verified": True})
            
            # Average ratings
            pipeline = [
                {
                    "$group": {
                        "_id": None,
                        "avg_overall_rating": {"$avg": "$accessibility_rating.overall_rating"},
                        "avg_threshold_rating": {"$avg": "$accessibility_rating.threshold_rating"},
                        "avg_entrance_rating": {"$avg": "$accessibility_rating.entrance_rating"},
                        "avg_interior_rating": {"$avg": "$accessibility_rating.interior_rating"},
                        "avg_service_rating": {"$avg": "$accessibility_rating.service_rating"}
                    }
                }
            ]
            
            rating_stats = list(self.collection.aggregate(pipeline))
            
            # Shop types distribution
            shop_types = list(self.collection.aggregate([
                {"$group": {"_id": "$shop_type", "count": {"$sum": 1}}},
                {"$sort": {"count": -1}}
            ]))
            
            # City distribution
            cities = list(self.collection.aggregate([
                {"$group": {"_id": "$location.city", "count": {"$sum": 1}}},
                {"$sort": {"count": -1}},
                {"$limit": 10}
            ]))
            
            return {
                "total_shops": total_shops,
                "verified_shops": verified_shops,
                "verification_rate": verified_shops / total_shops if total_shops > 0 else 0,
                "rating_statistics": rating_stats[0] if rating_stats else {},
                "shop_types": shop_types,
                "top_cities": cities
            }
            
        except Exception as e:
            logger.error(f"Error getting statistics: {e}")
            return {}
    
    def bulk_insert(self, shop_data_list: List[ShopAccessibilityData]) -> int:
        """
        Insert multiple shop data records
        
        Args:
            shop_data_list: List of ShopAccessibilityData objects
            
        Returns:
            Number of successfully inserted records
        """
        try:
            data_dicts = []
            now = datetime.utcnow()
            
            for shop_data in shop_data_list:
                data_dict = asdict(shop_data)
                data_dict['created_at'] = now
                data_dict['updated_at'] = now
                data_dicts.append(data_dict)
            
            result = self.collection.insert_many(data_dicts)
            logger.info(f"Bulk inserted {len(result.inserted_ids)} shop records")
            return len(result.inserted_ids)
            
        except Exception as e:
            logger.error(f"Error in bulk insert: {e}")
            return 0
    
    def close_connection(self):
        """Close MongoDB connection"""
        if self.client:
            self.client.close()
            logger.info("MongoDB connection closed")


# Example usage and utility functions
def create_sample_shop_data() -> ShopAccessibilityData:
    """Create sample shop data for testing"""
    location = ShopLocation(
        address="123 Main Street",
        city="Seoul",
        state="Seoul",
        country="South Korea",
        postal_code="12345",
        latitude=37.5665,
        longitude=126.9780
    )
    
    features = AccessibilityFeatures(
        has_ramp=True,
        has_automatic_door=True,
        has_wide_entrance=True,
        has_accessible_parking=True,
        has_wheelchair_accessible_seating=True
    )
    
    rating = AccessibilityRating(
        overall_rating=4.5,
        threshold_rating=5.0,
        entrance_rating=4.0,
        interior_rating=4.5,
        service_rating=4.0,
        user_feedback="Great accessibility features!",
        verified_by_staff=True,
        last_updated=datetime.utcnow()
    )
    
    ai_predictions = {
        "threshold_prediction": "low",
        "entrance_prediction": "ramp",
        "door_prediction": "automatic",
        "confidence_scores": {
            "threshold": 0.95,
            "entrance": 0.87,
            "door": 0.92
        }
    }
    
    return ShopAccessibilityData(
        shop_id="shop_001",
        shop_name="Accessible Cafe Seoul",
        shop_type="cafe",
        location=location,
        accessibility_features=features,
        accessibility_rating=rating,
        ai_predictions=ai_predictions,
        images=["image1.jpg", "image2.jpg"],
        verified=True,
        verified_by="admin"
    )


if __name__ == "__main__":
    # Example usage
    handler = MongoDBHandler()
    
    # Create sample data
    sample_shop = create_sample_shop_data()
    
    # Insert data
    success = handler.insert_shop_data(sample_shop)
    print(f"Insert successful: {success}")
    
    # Get data
    shop_data = handler.get_shop_by_id("shop_001")
    print(f"Retrieved shop: {shop_data['shop_name'] if shop_data else 'Not found'}")
    
    # Get statistics
    stats = handler.get_statistics()
    print(f"Database statistics: {stats}")
    
    # Close connection
    handler.close_connection()
