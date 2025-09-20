"""
Flask API Server for Accessibility Data
Provides REST API endpoints for shop accessibility data
"""

from flask import Flask, request, jsonify
from flask_cors import CORS
import logging
from datetime import datetime
from typing import Dict, List, Any
import os
from src.mongodb_handler import MongoDBHandler, ShopAccessibilityData, create_sample_shop_data

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Initialize Flask app
app = Flask(__name__)
CORS(app)  # Enable CORS for frontend integration

# Initialize MongoDB handler
mongodb_handler = MongoDBHandler()

@app.route('/health', methods=['GET'])
def health_check():
    """Health check endpoint"""
    return jsonify({
        "status": "healthy",
        "timestamp": datetime.utcnow().isoformat(),
        "database": "connected" if mongodb_handler.client else "disconnected"
    })

@app.route('/api/shops', methods=['POST'])
def create_shop():
    """Create new shop accessibility data"""
    try:
        data = request.get_json()
        
        # Validate required fields
        required_fields = ['shop_id', 'shop_name', 'shop_type', 'location']
        for field in required_fields:
            if field not in data:
                return jsonify({"error": f"Missing required field: {field}"}), 400
        
        # Create shop data object
        shop_data = ShopAccessibilityData(**data)
        
        # Insert into database
        success = mongodb_handler.insert_shop_data(shop_data)
        
        if success:
            return jsonify({
                "message": "Shop data created successfully",
                "shop_id": shop_data.shop_id
            }), 201
        else:
            return jsonify({"error": "Failed to create shop data"}), 500
            
    except Exception as e:
        logger.error(f"Error creating shop: {e}")
        return jsonify({"error": str(e)}), 500

@app.route('/api/shops/<shop_id>', methods=['GET'])
def get_shop(shop_id):
    """Get shop data by ID"""
    try:
        shop_data = mongodb_handler.get_shop_by_id(shop_id)
        
        if shop_data:
            # Convert ObjectId to string for JSON serialization
            if '_id' in shop_data:
                shop_data['_id'] = str(shop_data['_id'])
            return jsonify(shop_data)
        else:
            return jsonify({"error": "Shop not found"}), 404
            
    except Exception as e:
        logger.error(f"Error getting shop: {e}")
        return jsonify({"error": str(e)}), 500

@app.route('/api/shops/<shop_id>', methods=['PUT'])
def update_shop(shop_id):
    """Update shop data"""
    try:
        data = request.get_json()
        
        # Remove fields that shouldn't be updated
        data.pop('shop_id', None)
        data.pop('created_at', None)
        
        success = mongodb_handler.update_shop_data(shop_id, data)
        
        if success:
            return jsonify({"message": "Shop data updated successfully"})
        else:
            return jsonify({"error": "Shop not found or update failed"}), 404
            
    except Exception as e:
        logger.error(f"Error updating shop: {e}")
        return jsonify({"error": str(e)}), 500

@app.route('/api/shops/<shop_id>', methods=['DELETE'])
def delete_shop(shop_id):
    """Delete shop data"""
    try:
        success = mongodb_handler.delete_shop_data(shop_id)
        
        if success:
            return jsonify({"message": "Shop data deleted successfully"})
        else:
            return jsonify({"error": "Shop not found"}), 404
            
    except Exception as e:
        logger.error(f"Error deleting shop: {e}")
        return jsonify({"error": str(e)}), 500

@app.route('/api/shops/search', methods=['GET'])
def search_shops():
    """Search shops with various filters"""
    try:
        # Get query parameters
        city = request.args.get('city')
        state = request.args.get('state')
        country = request.args.get('country')
        shop_type = request.args.get('shop_type')
        min_rating = float(request.args.get('min_rating', 0))
        max_rating = float(request.args.get('max_rating', 5))
        features = request.args.getlist('features')
        latitude = request.args.get('latitude', type=float)
        longitude = request.args.get('longitude', type=float)
        max_distance = float(request.args.get('max_distance', 5))
        limit = int(request.args.get('limit', 50))
        
        results = []
        
        # Search by location
        if latitude and longitude:
            results = mongodb_handler.get_nearby_shops(
                latitude, longitude, max_distance
            )
        elif city or state or country:
            results = mongodb_handler.get_shops_by_location(city, state, country)
        elif features:
            results = mongodb_handler.get_shops_by_features(features)
        elif min_rating > 0 or max_rating < 5:
            results = mongodb_handler.get_shops_by_rating(min_rating, max_rating)
        else:
            # Get all shops if no specific filters
            results = list(mongodb_handler.collection.find().limit(limit))
        
        # Filter by shop type if specified
        if shop_type:
            results = [shop for shop in results if shop.get('shop_type') == shop_type]
        
        # Convert ObjectIds to strings
        for result in results:
            if '_id' in result:
                result['_id'] = str(result['_id'])
        
        return jsonify({
            "shops": results[:limit],
            "total": len(results),
            "filters": {
                "city": city,
                "state": state,
                "country": country,
                "shop_type": shop_type,
                "min_rating": min_rating,
                "max_rating": max_rating,
                "features": features,
                "latitude": latitude,
                "longitude": longitude,
                "max_distance": max_distance
            }
        })
        
    except Exception as e:
        logger.error(f"Error searching shops: {e}")
        return jsonify({"error": str(e)}), 500

@app.route('/api/shops/bulk', methods=['POST'])
def bulk_create_shops():
    """Create multiple shops at once"""
    try:
        data = request.get_json()
        
        if not isinstance(data, list):
            return jsonify({"error": "Expected array of shop data"}), 400
        
        shop_data_list = []
        for item in data:
            shop_data = ShopAccessibilityData(**item)
            shop_data_list.append(shop_data)
        
        inserted_count = mongodb_handler.bulk_insert(shop_data_list)
        
        return jsonify({
            "message": f"Successfully created {inserted_count} shops",
            "inserted_count": inserted_count,
            "total_requested": len(data)
        }), 201
        
    except Exception as e:
        logger.error(f"Error in bulk create: {e}")
        return jsonify({"error": str(e)}), 500

@app.route('/api/statistics', methods=['GET'])
def get_statistics():
    """Get database statistics"""
    try:
        stats = mongodb_handler.get_statistics()
        return jsonify(stats)
        
    except Exception as e:
        logger.error(f"Error getting statistics: {e}")
        return jsonify({"error": str(e)}), 500

@app.route('/api/shops/<shop_id>/verify', methods=['POST'])
def verify_shop(shop_id):
    """Verify shop accessibility data"""
    try:
        data = request.get_json()
        verified_by = data.get('verified_by', 'unknown')
        
        update_data = {
            'verified': True,
            'verified_by': verified_by,
            'verified_at': datetime.utcnow()
        }
        
        success = mongodb_handler.update_shop_data(shop_id, update_data)
        
        if success:
            return jsonify({"message": "Shop data verified successfully"})
        else:
            return jsonify({"error": "Shop not found"}), 404
            
    except Exception as e:
        logger.error(f"Error verifying shop: {e}")
        return jsonify({"error": str(e)}), 500

@app.route('/api/shops/<shop_id>/rate', methods=['POST'])
def rate_shop(shop_id):
    """Add or update accessibility rating"""
    try:
        data = request.get_json()
        
        # Validate rating data
        required_ratings = ['overall_rating', 'threshold_rating', 'entrance_rating', 
                          'interior_rating', 'service_rating']
        for rating in required_ratings:
            if rating not in data:
                return jsonify({"error": f"Missing required rating: {rating}"}), 400
            
            if not (0 <= data[rating] <= 5):
                return jsonify({"error": f"Rating {rating} must be between 0 and 5"}), 400
        
        # Add timestamp
        data['last_updated'] = datetime.utcnow()
        
        update_data = {'accessibility_rating': data}
        success = mongodb_handler.update_shop_data(shop_id, update_data)
        
        if success:
            return jsonify({"message": "Rating updated successfully"})
        else:
            return jsonify({"error": "Shop not found"}), 404
            
    except Exception as e:
        logger.error(f"Error rating shop: {e}")
        return jsonify({"error": str(e)}), 500

@app.route('/api/sample-data', methods=['POST'])
def create_sample_data():
    """Create sample data for testing"""
    try:
        sample_shop = create_sample_shop_data()
        success = mongodb_handler.insert_shop_data(sample_shop)
        
        if success:
            return jsonify({
                "message": "Sample data created successfully",
                "shop_id": sample_shop.shop_id
            })
        else:
            return jsonify({"error": "Failed to create sample data"}), 500
            
    except Exception as e:
        logger.error(f"Error creating sample data: {e}")
        return jsonify({"error": str(e)}), 500

@app.errorhandler(404)
def not_found(error):
    """Handle 404 errors"""
    return jsonify({"error": "Endpoint not found"}), 404

@app.errorhandler(500)
def internal_error(error):
    """Handle 500 errors"""
    return jsonify({"error": "Internal server error"}), 500

if __name__ == '__main__':
    # Get configuration from environment variables
    host = os.getenv('FLASK_HOST', '0.0.0.0')
    port = int(os.getenv('FLASK_PORT', 5000))
    debug = os.getenv('FLASK_DEBUG', 'False').lower() == 'true'
    
    logger.info(f"Starting Flask API server on {host}:{port}")
    app.run(host=host, port=port, debug=debug)
