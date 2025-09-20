# 🗄️ MongoDB Setup Guide for Accessibility Data

This guide will help you set up MongoDB to store accessibility data from shops and restaurants.

## 📋 **Prerequisites**

- Python 3.8+
- MongoDB 4.4+ (local or cloud)
- Git (for version control)

## 🚀 **Quick Setup Options**

### **Option 1: MongoDB Atlas (Cloud - Recommended)**

#### **1.1 Create MongoDB Atlas Account**
1. Go to [MongoDB Atlas](https://www.mongodb.com/cloud/atlas)
2. Sign up for a free account
3. Create a new cluster (free tier available)

#### **1.2 Configure Database Access**
1. Go to "Database Access" in the left sidebar
2. Click "Add New Database User"
3. Create a user with read/write permissions
4. Note down the username and password

#### **1.3 Configure Network Access**
1. Go to "Network Access" in the left sidebar
2. Click "Add IP Address"
3. Add your current IP address or use `0.0.0.0/0` for all IPs (less secure)

#### **1.4 Get Connection String**
1. Go to "Clusters" and click "Connect"
2. Choose "Connect your application"
3. Copy the connection string
4. Replace `<password>` with your database user password

**Example connection string:**
```
mongodb+srv://username:password@cluster0.xxxxx.mongodb.net/?retryWrites=true&w=majority
```

### **Option 2: Local MongoDB Installation**

#### **2.1 Install MongoDB Community Server**

**Windows:**
```bash
# Download from: https://www.mongodb.com/try/download/community
# Or use Chocolatey:
choco install mongodb

# Or use Scoop:
scoop install mongodb
```

**macOS:**
```bash
# Using Homebrew:
brew tap mongodb/brew
brew install mongodb-community

# Start MongoDB:
brew services start mongodb/brew/mongodb-community
```

**Linux (Ubuntu/Debian):**
```bash
# Import MongoDB public key:
wget -qO - https://www.mongodb.org/static/pgp/server-6.0.asc | sudo apt-key add -

# Create list file:
echo "deb [ arch=amd64,arm64 ] https://repo.mongodb.org/apt/ubuntu focal/mongodb-org/6.0 multiverse" | sudo tee /etc/apt/sources.list.d/mongodb-org-6.0.list

# Install MongoDB:
sudo apt-get update
sudo apt-get install -y mongodb-org

# Start MongoDB:
sudo systemctl start mongod
sudo systemctl enable mongod
```

#### **2.2 Local Connection String**
```
mongodb://localhost:27017/
```

## 🔧 **Project Setup**

### **1. Install Dependencies**
```bash
# Install MongoDB requirements
pip install -r requirements_mongodb.txt

# Or install individually:
pip install pymongo flask flask-cors python-dotenv
```

### **2. Environment Configuration**

Create a `.env` file in your project root:
```env
# MongoDB Configuration
MONGODB_URI=mongodb+srv://username:password@cluster0.xxxxx.mongodb.net/accessibility_db?retryWrites=true&w=majority
DATABASE_NAME=accessibility_db

# Flask Configuration
FLASK_HOST=0.0.0.0
FLASK_PORT=5000
FLASK_DEBUG=True

# API Configuration
API_SECRET_KEY=your-secret-key-here
```

### **3. Test MongoDB Connection**

Create a test script `test_mongodb.py`:
```python
from src.mongodb_handler import MongoDBHandler
import os
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

def test_connection():
    try:
        # Initialize handler
        handler = MongoDBHandler()
        
        # Test connection
        stats = handler.get_statistics()
        print("✅ MongoDB connection successful!")
        print(f"Database stats: {stats}")
        
        # Close connection
        handler.close_connection()
        
    except Exception as e:
        print(f"❌ MongoDB connection failed: {e}")

if __name__ == "__main__":
    test_connection()
```

Run the test:
```bash
python test_mongodb.py
```

## 🚀 **Running the API Server**

### **1. Start the API Server**
```bash
# Start the Flask API server
python src/api_server.py

# Or with environment variables:
FLASK_HOST=0.0.0.0 FLASK_PORT=5000 python src/api_server.py
```

### **2. Test API Endpoints**

**Health Check:**
```bash
curl http://localhost:5000/health
```

**Create Sample Data:**
```bash
curl -X POST http://localhost:5000/api/sample-data
```

**Get Statistics:**
```bash
curl http://localhost:5000/api/statistics
```

## 📊 **Database Schema**

### **Shop Accessibility Data Structure**
```json
{
  "shop_id": "shop_001",
  "shop_name": "Accessible Cafe Seoul",
  "shop_type": "cafe",
  "location": {
    "address": "123 Main Street",
    "city": "Seoul",
    "state": "Seoul",
    "country": "South Korea",
    "postal_code": "12345",
    "latitude": 37.5665,
    "longitude": 126.9780
  },
  "accessibility_features": {
    "has_ramp": true,
    "has_elevator": false,
    "has_automatic_door": true,
    "has_wide_entrance": true,
    "has_accessible_parking": true,
    "has_accessible_restroom": false,
    "has_braille_menu": false,
    "has_audio_menu": false,
    "has_wheelchair_accessible_seating": true,
    "has_service_animal_friendly": true
  },
  "accessibility_rating": {
    "overall_rating": 4.5,
    "threshold_rating": 5.0,
    "entrance_rating": 4.0,
    "interior_rating": 4.5,
    "service_rating": 4.0,
    "user_feedback": "Great accessibility features!",
    "verified_by_staff": true,
    "last_updated": "2024-01-15T10:30:00Z"
  },
  "ai_predictions": {
    "threshold_prediction": "low",
    "entrance_prediction": "ramp",
    "door_prediction": "automatic",
    "confidence_scores": {
      "threshold": 0.95,
      "entrance": 0.87,
      "door": 0.92
    }
  },
  "images": ["image1.jpg", "image2.jpg"],
  "created_at": "2024-01-15T10:00:00Z",
  "updated_at": "2024-01-15T10:30:00Z",
  "verified": true,
  "verified_by": "admin"
}
```

## 🔍 **API Endpoints**

### **Shop Management**
- `POST /api/shops` - Create new shop
- `GET /api/shops/<shop_id>` - Get shop by ID
- `PUT /api/shops/<shop_id>` - Update shop data
- `DELETE /api/shops/<shop_id>` - Delete shop data
- `POST /api/shops/bulk` - Create multiple shops

### **Search & Filter**
- `GET /api/shops/search` - Search shops with filters
  - Query parameters: `city`, `state`, `country`, `shop_type`, `min_rating`, `max_rating`, `features`, `latitude`, `longitude`, `max_distance`

### **Ratings & Verification**
- `POST /api/shops/<shop_id>/rate` - Add/update rating
- `POST /api/shops/<shop_id>/verify` - Verify shop data

### **Statistics**
- `GET /api/statistics` - Get database statistics

### **Utility**
- `GET /health` - Health check
- `POST /api/sample-data` - Create sample data

## 📈 **Usage Examples**

### **1. Create a New Shop**
```python
import requests

shop_data = {
    "shop_id": "shop_002",
    "shop_name": "Wheelchair Friendly Restaurant",
    "shop_type": "restaurant",
    "location": {
        "address": "456 Accessibility Ave",
        "city": "Seoul",
        "state": "Seoul",
        "country": "South Korea",
        "postal_code": "67890",
        "latitude": 37.5665,
        "longitude": 126.9780
    },
    "accessibility_features": {
        "has_ramp": True,
        "has_automatic_door": True,
        "has_wide_entrance": True,
        "has_accessible_parking": True,
        "has_wheelchair_accessible_seating": True
    },
    "accessibility_rating": {
        "overall_rating": 4.8,
        "threshold_rating": 5.0,
        "entrance_rating": 4.5,
        "interior_rating": 4.8,
        "service_rating": 4.5,
        "user_feedback": "Excellent accessibility!",
        "verified_by_staff": True
    },
    "ai_predictions": {
        "threshold_prediction": "none",
        "entrance_prediction": "ramp",
        "door_prediction": "automatic",
        "confidence_scores": {
            "threshold": 0.98,
            "entrance": 0.92,
            "door": 0.95
        }
    },
    "images": ["restaurant1.jpg", "restaurant2.jpg"],
    "verified": True,
    "verified_by": "admin"
}

response = requests.post('http://localhost:5000/api/shops', json=shop_data)
print(response.json())
```

### **2. Search for Accessible Shops**
```python
# Search by location
response = requests.get('http://localhost:5000/api/shops/search?city=Seoul&min_rating=4.0')

# Search by features
response = requests.get('http://localhost:5000/api/shops/search?features=has_ramp&features=has_automatic_door')

# Search nearby
response = requests.get('http://localhost:5000/api/shops/search?latitude=37.5665&longitude=126.9780&max_distance=2')
```

### **3. Update Shop Rating**
```python
rating_data = {
    "overall_rating": 4.2,
    "threshold_rating": 4.0,
    "entrance_rating": 4.5,
    "interior_rating": 4.0,
    "service_rating": 4.3,
    "user_feedback": "Good accessibility, could improve restroom access"
}

response = requests.post('http://localhost:5000/api/shops/shop_001/rate', json=rating_data)
```

## 🔒 **Security Considerations**

### **1. Environment Variables**
- Never commit `.env` files to version control
- Use strong passwords for database users
- Rotate API keys regularly

### **2. Network Security**
- Use MongoDB Atlas IP whitelisting
- Enable SSL/TLS connections
- Use authentication for API endpoints

### **3. Data Validation**
- Validate all input data
- Sanitize user inputs
- Implement rate limiting

## 🚀 **Production Deployment**

### **1. Environment Variables**
```env
# Production settings
MONGODB_URI=mongodb+srv://prod-user:secure-password@cluster0.xxxxx.mongodb.net/accessibility_db_prod
FLASK_HOST=0.0.0.0
FLASK_PORT=80
FLASK_DEBUG=False
API_SECRET_KEY=your-production-secret-key
```

### **2. Docker Deployment**
Create `Dockerfile`:
```dockerfile
FROM python:3.9-slim

WORKDIR /app

COPY requirements_mongodb.txt .
RUN pip install -r requirements_mongodb.txt

COPY . .

EXPOSE 5000

CMD ["python", "src/api_server.py"]
```

### **3. Docker Compose**
Create `docker-compose.yml`:
```yaml
version: '3.8'

services:
  api:
    build: .
    ports:
      - "5000:5000"
    environment:
      - MONGODB_URI=mongodb://mongo:27017/accessibility_db
    depends_on:
      - mongo

  mongo:
    image: mongo:6.0
    ports:
      - "27017:27017"
    volumes:
      - mongo_data:/data/db

volumes:
  mongo_data:
```

## 📊 **Monitoring & Maintenance**

### **1. Database Monitoring**
- Monitor connection pool usage
- Track query performance
- Set up alerts for errors

### **2. Backup Strategy**
- Enable automated backups in MongoDB Atlas
- Test restore procedures regularly
- Keep multiple backup copies

### **3. Performance Optimization**
- Create appropriate indexes
- Monitor slow queries
- Optimize data structure

## 🆘 **Troubleshooting**

### **Common Issues:**

1. **Connection Refused**
   - Check if MongoDB is running
   - Verify connection string
   - Check firewall settings

2. **Authentication Failed**
   - Verify username/password
   - Check database user permissions
   - Ensure correct database name

3. **SSL/TLS Errors**
   - Update connection string with SSL parameters
   - Check certificate validity
   - Verify network connectivity

### **Debug Commands:**
```bash
# Test MongoDB connection
mongo "mongodb+srv://username:password@cluster0.xxxxx.mongodb.net/accessibility_db"

# Check database status
python -c "from src.mongodb_handler import MongoDBHandler; h = MongoDBHandler(); print(h.get_statistics())"

# Test API endpoints
curl -v http://localhost:5000/health
```

---

**Your MongoDB setup is now ready for storing accessibility data! 🎉**

The system can handle thousands of shop records with efficient searching, filtering, and geospatial queries. Perfect for building a comprehensive accessibility database for your city!
