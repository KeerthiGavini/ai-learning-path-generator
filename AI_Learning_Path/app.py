#!/usr/bin/env python3
"""
🎯 AI-POWERED PERSONALIZED LEARNING PATH GENERATOR
📌 Complete Version with Skills Assessment, Study Plan, Progress Tracking
✅ Full working implementation with all requested features
"""

import os
import sys
import json
import numpy as np
import pandas as pd
import hashlib
from datetime import datetime, timedelta
from typing import Dict, List, Tuple, Optional, Any
from collections import defaultdict
import warnings
warnings.filterwarnings('ignore')
from ml_module import ml, create_metrics_chart, create_importance_chart

# Core Flask dependencies
from flask import Flask, render_template, request, redirect, url_for, session, jsonify, flash, send_from_directory
from flask_sqlalchemy import SQLAlchemy
from flask_login import LoginManager, UserMixin, login_user, logout_user, login_required, current_user
from werkzeug.security import generate_password_hash, check_password_hash
import secrets

# Visualization
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import io
import base64

# Machine Learning
from sklearn.tree import DecisionTreeClassifier
from sklearn.preprocessing import StandardScaler
import numpy as np

# ============================================================================
# APP CONFIGURATION
# ============================================================================

app = Flask(__name__, 
            static_folder='static',
            template_folder='templates')

# Configure app
app.config['SECRET_KEY'] = secrets.token_hex(32)
app.config['SQLALCHEMY_DATABASE_URI'] = 'sqlite:///learning_path.db'
app.config['SQLALCHEMY_TRACK_MODIFICATIONS'] = False
app.config['PERMANENT_SESSION_LIFETIME'] = timedelta(days=30)
app.config['UPLOAD_FOLDER'] = 'uploads'

# Initialize extensions
db = SQLAlchemy(app)
login_manager = LoginManager(app)
login_manager.login_view = 'login'

# Learning categories
LEARNING_CATEGORIES = [
    'Computer Science', 'Mathematics', 'Science', 'Engineering',
    'Business', 'Arts', 'Languages', 'Test Preparation',
    'Professional Development', 'Personal Development'
]

# Difficulty levels
DIFFICULTY_LEVELS = ['Beginner', 'Intermediate', 'Advanced', 'Expert']

# ============================================================================
# DATABASE MODELS
# ============================================================================

class User(UserMixin, db.Model):
    """User model"""
    __tablename__ = 'users'
    
    id = db.Column(db.Integer, primary_key=True)
    username = db.Column(db.String(50), unique=True, nullable=False)
    email = db.Column(db.String(100), unique=True, nullable=False)
    password_hash = db.Column(db.String(200), nullable=False)
    role = db.Column(db.String(20), default='student')
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    
    # Profile info
    full_name = db.Column(db.String(100))
    education_level = db.Column(db.String(50))
    learning_style = db.Column(db.String(50))  # visual, auditory, reading, kinesthetic
    preferred_categories = db.Column(db.Text)  # JSON string
    learning_goals = db.Column(db.Text)
    daily_study_time = db.Column(db.Integer, default=60)
    current_skill_level = db.Column(db.String(20), default='Beginner')
    target_skill_level = db.Column(db.String(20), default='Intermediate')
    
    # Assessment results
    last_assessment_score = db.Column(db.Float, default=0.0)
    assessment_taken = db.Column(db.Boolean, default=False)
    assessment_date = db.Column(db.DateTime)
    
    # Analytics
    total_study_time = db.Column(db.Integer, default=0)
    streak_days = db.Column(db.Integer, default=0)
    last_study_date = db.Column(db.DateTime)
    points = db.Column(db.Integer, default=0)
    
    # Relationships
    progress = db.relationship('Progress', backref='user', lazy=True, cascade='all, delete-orphan')
    assessments = db.relationship('Assessment', backref='user', lazy=True, cascade='all, delete-orphan')
    study_plans = db.relationship('StudyPlan', backref='user', lazy=True, cascade='all, delete-orphan')
    learning_paths = db.relationship('LearningPath', backref='user', lazy=True, cascade='all, delete-orphan')
    
    def set_password(self, password):
        self.password_hash = generate_password_hash(password)
    
    def check_password(self, password):
        return check_password_hash(self.password_hash, password)
    
    def get_preferred_categories(self):
        return json.loads(self.preferred_categories) if self.preferred_categories else []
    
    def add_points(self, points):
        self.points += points
        db.session.commit()

class Category(db.Model):
    """Learning category"""
    __tablename__ = 'categories'
    
    id = db.Column(db.Integer, primary_key=True)
    name = db.Column(db.String(100), unique=True, nullable=False)
    description = db.Column(db.Text)
    icon = db.Column(db.String(50))
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    
    # Relationships
    topics = db.relationship('Topic', backref='category', lazy=True, cascade='all, delete-orphan')

class Topic(db.Model):
    """Learning topic"""
    __tablename__ = 'topics'
    
    id = db.Column(db.Integer, primary_key=True)
    title = db.Column(db.String(200), nullable=False)
    description = db.Column(db.Text, nullable=False)
    category_id = db.Column(db.Integer, db.ForeignKey('categories.id'))
    difficulty = db.Column(db.String(20), nullable=False)
    prerequisites = db.Column(db.Text)
    estimated_time = db.Column(db.Integer, default=120)
    order = db.Column(db.Integer, default=0)
    is_active = db.Column(db.Boolean, default=True)
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    
    # Relationships
    resources = db.relationship('Resource', backref='topic', lazy=True, cascade='all, delete-orphan')
    progress = db.relationship('Progress', backref='topic', lazy=True, cascade='all, delete-orphan')
    assessments = db.relationship('Assessment', backref='topic', lazy=True, cascade='all, delete-orphan')

class Resource(db.Model):
    """Learning resource"""
    __tablename__ = 'resources'
    
    id = db.Column(db.Integer, primary_key=True)
    title = db.Column(db.String(200), nullable=False)
    description = db.Column(db.Text)
    url = db.Column(db.String(500))
    resource_type = db.Column(db.String(50))  # video, article, interactive, quiz
    topic_id = db.Column(db.Integer, db.ForeignKey('topics.id'))
    difficulty = db.Column(db.String(20))
    duration = db.Column(db.Integer)
    is_free = db.Column(db.Boolean, default=True)
    rating = db.Column(db.Float, default=0.0)
    tags = db.Column(db.Text)
    created_at = db.Column(db.DateTime, default=datetime.utcnow)

class Progress(db.Model):
    """User progress tracker"""
    __tablename__ = 'progress'
    
    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey('users.id'))
    topic_id = db.Column(db.Integer, db.ForeignKey('topics.id'))
    status = db.Column(db.String(20), default='not_started')
    confidence_score = db.Column(db.Float, default=0.0)
    time_spent = db.Column(db.Integer, default=0)
    started_at = db.Column(db.DateTime)
    completed_at = db.Column(db.DateTime)
    updated_at = db.Column(db.DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)
    
    __table_args__ = (db.UniqueConstraint('user_id', 'topic_id', name='_user_topic_uc'),)

class Assessment(db.Model):
    """Assessment results"""
    __tablename__ = 'assessments'
    
    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey('users.id'))
    topic_id = db.Column(db.Integer, db.ForeignKey('topics.id'))
    score = db.Column(db.Float, nullable=False)
    total_questions = db.Column(db.Integer, default=10)
    correct_answers = db.Column(db.Integer)
    time_taken = db.Column(db.Integer)
    responses = db.Column(db.Text)
    taken_at = db.Column(db.DateTime, default=datetime.utcnow)
    skill_level_before = db.Column(db.String(20))
    skill_level_after = db.Column(db.String(20))

class StudyPlan(db.Model):
    """Personalized study plan"""
    __tablename__ = 'study_plans'
    
    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey('users.id'))
    name = db.Column(db.String(200))
    description = db.Column(db.Text)
    assessment_score = db.Column(db.Float)
    skill_level_before = db.Column(db.String(20))
    skill_level_target = db.Column(db.String(20))
    duration_weeks = db.Column(db.Integer)
    weekly_hours = db.Column(db.Integer)
    topics = db.Column(db.Text)
    resources = db.Column(db.Text)
    progress = db.Column(db.Float, default=0.0)
    is_active = db.Column(db.Boolean, default=True)
    created_at = db.Column(db.DateTime, default=datetime.utcnow)

class LearningPath(db.Model):
    """AI-generated learning path"""
    __tablename__ = 'learning_paths'
    
    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey('users.id'))
    name = db.Column(db.String(200), nullable=False)
    description = db.Column(db.Text)
    topics = db.Column(db.Text, nullable=False)
    current_topic_index = db.Column(db.Integer, default=0)
    progress = db.Column(db.Float, default=0.0)
    is_active = db.Column(db.Boolean, default=True)
    created_at = db.Column(db.DateTime, default=datetime.utcnow)

# ============================================================================
# DATABASE INITIALIZATION
# ============================================================================

def init_database():
    """Initialize the database with all tables and sample data"""
    with app.app_context():
        # Create all tables
        db.create_all()
        print("✅ Database tables created successfully!")
        
        # Create sample data if tables are empty
        create_sample_data()
        
        print("✅ Database initialization complete!")

def create_sample_data():
    """Create sample data for the application"""
    
    # Check if categories already exist
    if Category.query.count() == 0:
        print("📝 Creating categories...")
        categories = [
            ('Computer Science', 'Programming, algorithms, and software development', '💻'),
            ('Mathematics', 'Algebra, calculus, statistics, and more', '📐'),
            ('Science', 'Physics, chemistry, biology, and earth sciences', '🔬'),
            ('Business', 'Management, finance, marketing, and entrepreneurship', '💼'),
            ('Arts', 'Music, painting, literature, and performing arts', '🎨'),
            ('Languages', 'English, Spanish, French, and other languages', '🌐'),
            ('Test Preparation', 'SAT, GRE, GMAT, and other test prep', '📝'),
            ('Professional Development', 'Career skills and professional growth', '👔'),
            ('Personal Development', 'Personal growth and life skills', '🧠')
        ]
        
        for name, desc, icon in categories:
            category = Category(name=name, description=desc, icon=icon)
            db.session.add(category)
        
        try:
            db.session.commit()
            print("✅ Categories created successfully!")
        except Exception as e:
            db.session.rollback()
            print(f"❌ Error creating categories: {e}")
            return
    
    # Create Computer Science topics
    if Topic.query.count() == 0:
        print("📝 Creating topics...")
        cs_category = Category.query.filter_by(name='Computer Science').first()
        
        if cs_category:
            topics = [
                ('Python Basics', 'Learn Python programming fundamentals', 'Beginner', 180),
                ('Web Development', 'HTML, CSS, and JavaScript basics', 'Beginner', 240),
                ('Data Structures', 'Arrays, linked lists, stacks, queues', 'Intermediate', 300),
                ('Algorithms', 'Sorting, searching, and optimization algorithms', 'Intermediate', 360),
                ('Database Design', 'SQL and database management', 'Intermediate', 240),
                ('Object-Oriented Programming', 'Classes, objects, inheritance, polymorphism', 'Advanced', 300),
                ('Software Engineering', 'Design patterns and best practices', 'Advanced', 360),
                ('Machine Learning', 'AI and ML fundamentals', 'Expert', 480),
                ('Cloud Computing', 'AWS, Azure, and cloud services', 'Expert', 420)
            ]
            
            for i, (title, desc, difficulty, time) in enumerate(topics):
                topic = Topic(
                    title=title,
                    description=desc,
                    category_id=cs_category.id,
                    difficulty=difficulty,
                    order=i,
                    estimated_time=time
                )
                db.session.add(topic)
            
            try:
                db.session.commit()
                print("✅ Topics created successfully!")
            except Exception as e:
                db.session.rollback()
                print(f"❌ Error creating topics: {e}")
                return
    
    # Create resources
    if Resource.query.count() == 0:
        print("📝 Creating resources...")
        # Get Python Basics topic
        python_topic = Topic.query.filter_by(title='Python Basics').first()
        
        if python_topic:
            resources = [
                ('Python Official Tutorial', 'Official Python documentation and tutorial',
                 'https://docs.python.org/3/tutorial/', 'article', 'Beginner', 120, 4.8),
                ('Python Crash Course Video', 'Complete Python course for beginners',
                 'https://www.youtube.com/watch?v=rfscVS0vtbw', 'video', 'Beginner', 240, 4.7),
                ('Python Exercises', 'Practice Python with interactive exercises',
                 'https://www.practicepython.org/', 'interactive', 'Beginner', 90, 4.5),
                ('Python Projects for Beginners', 'Build real Python projects',
                 'https://www.freecodecamp.org/news/python-projects-for-beginners/', 'article', 'Beginner', 180, 4.6),
                ('Advanced Python Concepts', 'Learn advanced Python features',
                 'https://realpython.com/', 'article', 'Intermediate', 150, 4.8)
            ]
            
            for title, desc, url, rtype, difficulty, duration, rating in resources:
                resource = Resource(
                    title=title,
                    description=desc,
                    url=url,
                    resource_type=rtype,
                    topic_id=python_topic.id,
                    difficulty=difficulty,
                    duration=duration,
                    rating=rating,
                    tags=json.dumps(['python', 'programming', 'tutorial'])
                )
                db.session.add(resource)
            
            try:
                db.session.commit()
                print("✅ Resources created successfully!")
            except Exception as e:
                db.session.rollback()
                print(f"❌ Error creating resources: {e}")
                return
    
    # Create admin user if not exists
    if User.query.filter_by(username='admin').count() == 0:
        print("📝 Creating admin user...")
        admin = User(
            username='admin',
            email='admin@learning.com',
            role='admin',
            full_name='Administrator',
            current_skill_level='Expert',
            target_skill_level='Expert',
            assessment_taken=True,
            last_assessment_score=95.0,
            daily_study_time=120
        )
        admin.set_password('admin123')
        db.session.add(admin)
        
        try:
            db.session.commit()
            print("✅ Admin user created: username='admin', password='admin123'")
        except Exception as e:
            db.session.rollback()
            print(f"❌ Error creating admin user: {e}")
            return
    
    print("✅ Sample data created successfully!")

# ============================================================================
# ASSESSMENT SYSTEM
# ============================================================================

class AssessmentEngine:
    """Engine for managing assessments"""
    
    # Question bank for different categories and difficulty levels
    QUESTION_BANKS = {
        'Computer Science': {
            'Beginner': [
                {
                    'id': 1,
                    'question': 'What does HTML stand for?',
                    'options': [
                        'Hyper Text Markup Language',
                        'High Tech Modern Language',
                        'Hyper Transfer Markup Language',
                        'Home Tool Markup Language'
                    ],
                    'correct': 0,
                    'points': 1
                },
                {
                    'id': 2,
                    'question': 'Which language is primarily used for web development?',
                    'options': ['Python', 'JavaScript', 'Java', 'C++'],
                    'correct': 1,
                    'points': 1
                },
                {
                    'id': 3,
                    'question': 'What is the output of 2 + "2" in JavaScript?',
                    'options': ['4', '22', 'Error', 'undefined'],
                    'correct': 1,
                    'points': 2
                },
                {
                    'id': 4,
                    'question': 'Which data structure uses LIFO principle?',
                    'options': ['Queue', 'Stack', 'Array', 'Linked List'],
                    'correct': 1,
                    'points': 2
                },
                {
                    'id': 5,
                    'question': 'What does CSS stand for?',
                    'options': [
                        'Computer Style Sheets',
                        'Creative Style System',
                        'Cascading Style Sheets',
                        'Colorful Style Sheets'
                    ],
                    'correct': 2,
                    'points': 1
                },
                {
                    'id': 6,
                    'question': 'Which tag is used for the largest heading in HTML?',
                    'options': ['<h6>', '<heading>', '<h1>', '<head>'],
                    'correct': 2,
                    'points': 1
                },
                {
                    'id': 7,
                    'question': 'What is the purpose of SQL?',
                    'options': [
                        'To style web pages',
                        'To manage databases',
                        'To create animations',
                        'To handle server requests'
                    ],
                    'correct': 1,
                    'points': 2
                },
                {
                    'id': 8,
                    'question': 'Which of these is NOT a programming language?',
                    'options': ['Python', 'HTML', 'Java', 'C++'],
                    'correct': 1,
                    'points': 2
                },
                {
                    'id': 9,
                    'question': 'What does API stand for?',
                    'options': [
                        'Application Programming Interface',
                        'Advanced Programming Interface',
                        'Application Program Integration',
                        'Automated Programming Interface'
                    ],
                    'correct': 0,
                    'points': 2
                },
                {
                    'id': 10,
                    'question': 'Which protocol is used for secure web browsing?',
                    'options': ['HTTP', 'FTP', 'HTTPS', 'SMTP'],
                    'correct': 2,
                    'points': 1
                }
            ],
            'Intermediate': [
                {
                    'id': 11,
                    'question': 'What is the time complexity of binary search?',
                    'options': ['O(1)', 'O(log n)', 'O(n)', 'O(n²)'],
                    'correct': 1,
                    'points': 3
                },
                {
                    'id': 12,
                    'question': 'In Python, what is the difference between list and tuple?',
                    'options': [
                        'List is mutable, tuple is immutable',
                        'List is faster than tuple',
                        'Tuple can store more elements',
                        'List uses more memory'
                    ],
                    'correct': 0,
                    'points': 3
                },
                {
                    'id': 13,
                    'question': 'What is encapsulation in OOP?',
                    'options': [
                        'Binding data and methods together',
                        'Creating multiple instances',
                        'Inheriting properties',
                        'Hiding implementation details'
                    ],
                    'correct': 0,
                    'points': 3
                },
                {
                    'id': 14,
                    'question': 'Which algorithm is used for shortest path finding?',
                    'options': ["Dijkstra's", 'Bubble Sort', 'Binary Search', 'Quick Sort'],
                    'correct': 0,
                    'points': 3
                },
                {
                    'id': 15,
                    'question': 'What is a REST API?',
                    'options': [
                        'An API that uses REST architectural style',
                        'A database management system',
                        'A programming language',
                        'A web framework'
                    ],
                    'correct': 0,
                    'points': 3
                }
            ]
        },
        'Mathematics': {
            'Beginner': [
                {
                    'id': 16,
                    'question': 'What is the value of π (pi) to two decimal places?',
                    'options': ['3.14', '3.15', '3.16', '3.17'],
                    'correct': 0,
                    'points': 1
                },
                {
                    'id': 17,
                    'question': 'Solve for x: 2x + 5 = 15',
                    'options': ['5', '10', '7.5', '20'],
                    'correct': 0,
                    'points': 1
                },
                {
                    'id': 18,
                    'question': 'What is the area of a rectangle with length 5 and width 3?',
                    'options': ['8', '15', '16', '30'],
                    'correct': 1,
                    'points': 1
                }
            ]
        }
    }
    
    def generate_assessment(self, category, current_level, target_level):
        """Generate assessment questions based on current and target levels"""
        questions = []
        
        if category in self.QUESTION_BANKS:
            # Get questions from current level
            if current_level in self.QUESTION_BANKS[category]:
                questions.extend(self.QUESTION_BANKS[category][current_level])
            
            # If target level is higher, include some questions from next level
            levels = ['Beginner', 'Intermediate', 'Advanced', 'Expert']
            current_idx = levels.index(current_level) if current_level in levels else 0
            target_idx = levels.index(target_level) if target_level in levels else 0
            
            if target_idx > current_idx:
                next_level = levels[min(current_idx + 1, len(levels) - 1)]
                if next_level in self.QUESTION_BANKS[category]:
                    questions.extend(self.QUESTION_BANKS[category][next_level][:3])
        
        # Ensure we have at least 10 questions
        if len(questions) < 10:
            # Add more beginner questions if needed
            if 'Beginner' in self.QUESTION_BANKS[category]:
                questions.extend(self.QUESTION_BANKS[category]['Beginner'][:10])
        
        return questions[:15]  # Limit to 15 questions max
    
    def calculate_score(self, questions, responses):
        """Calculate assessment score"""
        total_points = 0
        earned_points = 0
        correct_count = 0
        
        for question in questions:
            total_points += question['points']
            # Try both formats: with and without "question_" prefix
            qid1 = str(question['id'])  # Original format
            qid2 = f"question_{question['id']}"  # New format
            
            # Check which format exists in responses
            if qid1 in responses:
                qid = qid1
            elif qid2 in responses:
                qid = qid2
            else:
                continue  # Question not answered
            
            if qid in responses:
                try:
                    user_answer = int(responses[qid])
                    if user_answer == question['correct']:
                        earned_points += question['points']
                        correct_count += 1
                except (ValueError, TypeError):
                    continue
        
        percentage = (earned_points / total_points * 100) if total_points > 0 else 0
        
        return {
            'score': percentage,
            'correct': correct_count,
            'total': len(questions),
            'points_earned': earned_points,
            'total_points': total_points
        }
    
    def determine_skill_level(self, score):
        """Determine skill level based on score"""
        if score >= 90:
            return 'Expert'
        elif score >= 75:
            return 'Advanced'
        elif score >= 60:
            return 'Intermediate'
        elif score >= 40:
            return 'Beginner'
        else:
            return 'Beginner'

# Initialize assessment engine
assessment_engine = AssessmentEngine()

# ============================================================================
# AI LEARNING ENGINE
# ============================================================================

class LearningEngine:
    """AI engine for personalized learning"""
    
    def __init__(self):
        self.scaler = StandardScaler()
    
    def generate_study_plan(self, user, assessment_score, category, current_level, target_level):
        """Generate personalized study plan"""
        
        # Determine study duration based on gap between levels
        levels = ['Beginner', 'Intermediate', 'Advanced', 'Expert']
        current_idx = levels.index(current_level) if current_level in levels else 0
        target_idx = levels.index(target_level) if target_level in levels else 0
        
        level_gap = target_idx - current_idx
        duration_weeks = max(2, level_gap * 2)  # 2 weeks per level gap
        
        # Calculate weekly hours based on user's daily study time
        weekly_hours = (user.daily_study_time * 5) / 60  # Assuming 5 days per week
        
        # Get relevant topics for the category
        category_obj = Category.query.filter_by(name=category).first()
        topics = []
        
        if category_obj:
            # Get topics at appropriate difficulty levels
            difficulty_levels = self._get_relevant_difficulties(current_level, target_level)
            topics = Topic.query.filter(
                Topic.category_id == category_obj.id,
                Topic.difficulty.in_(difficulty_levels),
                Topic.is_active == True
            ).order_by(Topic.order).all()
        
        # Create weekly schedule
        weekly_schedule = self._create_weekly_schedule(topics, duration_weeks, weekly_hours)
        
        # Get resource recommendations
        resource_recommendations = {}
        for topic in topics[:10]:  # Limit to 10 topics
            resources = Resource.query.filter_by(topic_id=topic.id).limit(3).all()
            resource_recommendations[topic.id] = [
                {
                    'id': r.id,
                    'title': r.title,
                    'type': r.resource_type,
                    'url': r.url,
                    'duration': r.duration
                }
                for r in resources
            ]
        
        # Generate study plan name
        plan_name = f"{category} Mastery Plan - From {current_level} to {target_level}"
        
        return {
            'name': plan_name,
            'description': f"Personalized study plan to advance from {current_level} to {target_level} level in {category}",
            'assessment_score': assessment_score,
            'skill_level_before': current_level,
            'skill_level_target': target_level,
            'duration_weeks': duration_weeks,
            'weekly_hours': weekly_hours,
            'weekly_schedule': weekly_schedule,
            'resource_recommendations': resource_recommendations
        }
    
    def _get_relevant_difficulties(self, current_level, target_level):
        """Get relevant difficulty levels based on current and target levels"""
        difficulty_map = {
            'Beginner': ['Beginner'],
            'Intermediate': ['Beginner', 'Intermediate'],
            'Advanced': ['Intermediate', 'Advanced'],
            'Expert': ['Advanced', 'Expert']
        }
        
        relevant_levels = set()
        levels = ['Beginner', 'Intermediate', 'Advanced', 'Expert']
        current_idx = levels.index(current_level) if current_level in levels else 0
        target_idx = levels.index(target_level) if target_level in levels else 0
        
        for i in range(current_idx, min(target_idx + 1, len(levels))):
            level = levels[i]
            if level in difficulty_map:
                relevant_levels.update(difficulty_map[level])
        
        return list(relevant_levels)
    
    def _create_weekly_schedule(self, topics, duration_weeks, weekly_hours):
        """Create weekly study schedule"""
        schedule = {}
        total_minutes = weekly_hours * 60
        current_week = 1
        current_minutes = 0
        
        for topic in topics:
            if current_minutes + topic.estimated_time > total_minutes:
                current_week += 1
                current_minutes = 0
                if current_week > duration_weeks:
                    break
            
            week_key = f"Week {current_week}"
            if week_key not in schedule:
                schedule[week_key] = []
            
            schedule[week_key].append({
                'topic_id': topic.id,
                'title': topic.title,
                'estimated_time': topic.estimated_time,
                'difficulty': topic.difficulty
            })
            
            current_minutes += topic.estimated_time
        
        return schedule

# Initialize learning engine
learning_engine = LearningEngine()

# ============================================================================
# VISUALIZATION HELPER
# ============================================================================

class ProgressVisualizer:
    """Helper for creating progress visualizations"""
    
    @staticmethod
    def create_progress_chart(progress_data):
        """Create progress chart"""
        plt.figure(figsize=(10, 6))
        
        # Prepare data
        dates = []
        scores = []
        completed = []
        
        for data in progress_data:
            if data.get('date') and data.get('score'):
                dates.append(data['date'])
                scores.append(data['score'])
                completed.append(1 if data.get('completed', False) else 0)
        
        if len(dates) > 1:
            # Plot scores
            plt.plot(dates, scores, 'b-', marker='o', linewidth=2, markersize=8, label='Score')
            
            # Plot completed markers
            for i, comp in enumerate(completed):
                if comp:
                    plt.plot(dates[i], scores[i], 'go', markersize=10)
        
        plt.xlabel('Date')
        plt.ylabel('Score (%)')
        plt.title('Learning Progress Over Time')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.xticks(rotation=45)
        plt.tight_layout()
        
        # Save to buffer
        buf = io.BytesIO()
        plt.savefig(buf, format='png', dpi=100)
        buf.seek(0)
        plt.close()
        
        # Encode to base64
        img_str = base64.b64encode(buf.read()).decode('utf-8')
        return img_str
    
    @staticmethod
    def create_skill_chart(skill_levels):
        """Create skill level radar chart"""
        skills = list(skill_levels.keys())
        values = list(skill_levels.values())
        
        plt.figure(figsize=(8, 6))
        bars = plt.bar(skills, values, color=['#4CAF50', '#2196F3', '#FF9800', '#F44336'])
        
        # Add value labels
        for bar, value in zip(bars, values):
            plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1,
                    f'{value}%', ha='center', va='bottom')
        
        plt.xlabel('Skills')
        plt.ylabel('Proficiency (%)')
        plt.title('Skill Proficiency Levels')
        plt.ylim(0, 100)
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        
        # Save to buffer
        buf = io.BytesIO()
        plt.savefig(buf, format='png', dpi=100)
        buf.seek(0)
        plt.close()
        
        # Encode to base64
        img_str = base64.b64encode(buf.read()).decode('utf-8')
        return img_str

# ============================================================================
# FLASK ROUTES
# ============================================================================

@login_manager.user_loader
def load_user(user_id):
    return User.query.get(int(user_id))

@app.route('/')
def index():
    """Home page"""
    if current_user.is_authenticated:
        return redirect(url_for('dashboard'))
    
    categories = Category.query.limit(6).all()
    return render_template('index.html', categories=categories)

@app.route('/register', methods=['GET', 'POST'])
def register():
    """User registration"""
    if current_user.is_authenticated:
        return redirect(url_for('dashboard'))
    
    if request.method == 'POST':
        username = request.form.get('username')
        email = request.form.get('email')
        password = request.form.get('password')
        confirm_password = request.form.get('confirm_password')
        
        # Validation
        if password != confirm_password:
            flash('Passwords do not match!', 'danger')
            return redirect(url_for('register'))
        
        if User.query.filter_by(username=username).first():
            flash('Username already exists!', 'danger')
            return redirect(url_for('register'))
        
        if User.query.filter_by(email=email).first():
            flash('Email already registered!', 'danger')
            return redirect(url_for('register'))
        
        # Create user
        user = User(
            username=username,
            email=email,
            created_at=datetime.utcnow()
        )
        user.set_password(password)
        
        try:
            db.session.add(user)
            db.session.commit()
            flash('Registration successful! Please login.', 'success')
            return redirect(url_for('login'))
        except Exception as e:
            db.session.rollback()
            flash(f'Registration failed: {str(e)}', 'danger')
            return redirect(url_for('register'))
    
    return render_template('register.html')

@app.route('/login', methods=['GET', 'POST'])
def login():
    """User login"""
    if current_user.is_authenticated:
        return redirect(url_for('dashboard'))
    
    if request.method == 'POST':
        username = request.form.get('username')
        password = request.form.get('password')
        remember = bool(request.form.get('remember'))
        
        user = User.query.filter_by(username=username).first()
        
        if user and user.check_password(password):
            login_user(user, remember=remember)
            flash('Login successful!', 'success')
            
            # Update last login
            user.last_study_date = datetime.utcnow()
            db.session.commit()
            
            return redirect(url_for('dashboard'))
        else:
            flash('Invalid username or password', 'danger')
    
    return render_template('login.html')

@app.route('/logout')
@login_required
def logout():
    """User logout"""
    logout_user()
    flash('You have been logged out.', 'info')
    return redirect(url_for('index'))

@app.route('/dashboard')
@login_required
def dashboard():
    """User dashboard"""
    
    # Get user's active study plan
    active_study_plan = StudyPlan.query.filter_by(
        user_id=current_user.id,
        is_active=True
    ).first()
    
    # Get user's active learning path
    active_learning_path = LearningPath.query.filter_by(
        user_id=current_user.id,
        is_active=True
    ).first()
    
    # Get progress statistics
    progress_stats = {
        'total_topics': Progress.query.filter_by(user_id=current_user.id).count(),
        'completed_topics': Progress.query.filter_by(user_id=current_user.id, status='completed').count(),
        'in_progress': Progress.query.filter_by(user_id=current_user.id, status='in_progress').count(),
        'avg_confidence': db.session.query(db.func.avg(Progress.confidence_score)).filter(
            Progress.user_id == current_user.id,
            Progress.status == 'completed'
        ).scalar() or 0
    }
    
    # Get recent progress
    recent_progress = Progress.query.filter_by(
        user_id=current_user.id
    ).order_by(Progress.updated_at.desc()).limit(5).all()
    
    # Get recent assessments
    recent_assessments = Assessment.query.filter_by(
        user_id=current_user.id
    ).order_by(Assessment.taken_at.desc()).limit(3).all()
    
    # Calculate streak
    today = datetime.utcnow().date()
    if current_user.last_study_date:
        last_date = current_user.last_study_date.date()
        if (today - last_date).days == 1:
            current_user.streak_days += 1
        elif (today - last_date).days > 1:
            current_user.streak_days = 1
        current_user.last_study_date = datetime.utcnow()
    else:
        current_user.streak_days = 1
        current_user.last_study_date = datetime.utcnow()
    
    try:
        db.session.commit()
    except:
        db.session.rollback()
    
    return render_template('dashboard.html',
                         active_study_plan=active_study_plan,
                         active_learning_path=active_learning_path,
                         progress_stats=progress_stats,
                         recent_progress=recent_progress,
                         recent_assessments=recent_assessments)

@app.route('/profile', methods=['GET', 'POST'])
@login_required
def profile():
    """User profile"""
    
    if request.method == 'POST':
        current_user.full_name = request.form.get('full_name')
        current_user.education_level = request.form.get('education_level')
        current_user.learning_style = request.form.get('learning_style')
        current_user.learning_goals = request.form.get('learning_goals')
        current_user.daily_study_time = int(request.form.get('daily_study_time', 60))
        
        # Get current and target skill levels
        current_user.current_skill_level = request.form.get('current_skill_level', 'Beginner')
        current_user.target_skill_level = request.form.get('target_skill_level', 'Intermediate')
        
        # Handle preferred categories
        preferred_categories = request.form.getlist('preferred_categories')
        current_user.preferred_categories = json.dumps(preferred_categories)
        
        try:
            db.session.commit()
            flash('Profile updated successfully!', 'success')
        except Exception as e:
            db.session.rollback()
            flash(f'Error updating profile: {str(e)}', 'danger')
        
        return redirect(url_for('profile'))
    
    return render_template('profile.html',
                         categories=LEARNING_CATEGORIES,
                         difficulty_levels=DIFFICULTY_LEVELS)

@app.route('/assessment/setup', methods=['GET', 'POST'])
@login_required
def assessment_setup():
    """Setup assessment based on user profile"""
    
    if request.method == 'POST':
        # Get assessment parameters
        category = request.form.get('category')
        current_level = request.form.get('current_level', current_user.current_skill_level)
        target_level = request.form.get('target_level', current_user.target_skill_level)
        
        # Store in session
        session['assessment_category'] = category
        session['assessment_current_level'] = current_level
        session['assessment_target_level'] = target_level
        
        return redirect(url_for('take_assessment'))
    
    # GET request - show setup form
    return render_template('assessment_setup.html',
                         categories=LEARNING_CATEGORIES,
                         difficulty_levels=DIFFICULTY_LEVELS)

@app.route('/assessment/take')
@login_required
def take_assessment():
    """Take assessment"""
    
    # Get assessment parameters from session
    category = session.get('assessment_category', 'Computer Science')
    current_level = session.get('assessment_current_level', 'Beginner')
    target_level = session.get('assessment_target_level', 'Intermediate')
    
    print(f"DEBUG: Generating assessment for {category}")
    print(f"DEBUG: Current level: {current_level}, Target: {target_level}")
    
    # Generate assessment questions
    questions = assessment_engine.generate_assessment(category, current_level, target_level)
    
    if not questions:
        print(f"DEBUG: No questions generated!")
        flash('No assessment questions available for this category.', 'warning')
        return redirect(url_for('assessment_setup'))
    
    print(f"DEBUG: Generated {len(questions)} questions")
    for i, q in enumerate(questions[:2]):  # Print first 2 questions
        print(f"DEBUG: Question {i+1}: {q['question'][:50]}...")
    
    # Store questions in session for scoring
    session['assessment_questions'] = questions
    session['assessment_category'] = category
    session['assessment_current_level'] = current_level
    session['assessment_target_level'] = target_level
    
    # Save session
    session.modified = True
    
    return render_template('take_assessment.html',
                         questions=questions,
                         category=category,
                         current_level=current_level,
                         target_level=target_level)

@app.route('/assessment/submit', methods=['POST'])
@login_required
def submit_assessment():
    """Submit and score assessment"""
    
    # Get questions from session
    questions = session.get('assessment_questions', [])
    category = session.get('assessment_category', 'Computer Science')
    current_level = session.get('assessment_current_level', 'Beginner')
    target_level = session.get('assessment_target_level', 'Intermediate')
    
    if not questions:
        flash('No assessment data found. Please start a new assessment.', 'warning')
        return redirect(url_for('assessment_setup'))
    
    # Calculate score
    responses = request.form.to_dict()
    score_result = assessment_engine.calculate_score(questions, responses)
    
    # Determine new skill level
    new_skill_level = assessment_engine.determine_skill_level(score_result['score'])
    
    # Save assessment result
    assessment = Assessment(
        user_id=current_user.id,
        topic_id=None,  # General assessment, not topic-specific
        score=score_result['score'],
        total_questions=score_result['total'],
        correct_answers=score_result['correct'],
        time_taken=0,  # Could implement timing
        responses=json.dumps(responses),
        skill_level_before=current_level,
        skill_level_after=new_skill_level
    )
    
    try:
        db.session.add(assessment)
        
        # Update user's assessment data
        current_user.last_assessment_score = score_result['score']
        current_user.assessment_taken = True
        current_user.assessment_date = datetime.utcnow()
        current_user.current_skill_level = new_skill_level
        
        db.session.commit()
        
        # Clear session data
        session.pop('assessment_questions', None)
        session.pop('assessment_category', None)
        session.pop('assessment_current_level', None)
        session.pop('assessment_target_level', None)
        
        # Generate study plan based on assessment results
        study_plan_data = learning_engine.generate_study_plan(
            current_user,
            score_result['score'],
            category,
            current_level,
            target_level
        )
        
        # Save study plan
        study_plan = StudyPlan(
            user_id=current_user.id,
            name=study_plan_data['name'],
            description=study_plan_data['description'],
            assessment_score=study_plan_data['assessment_score'],
            skill_level_before=study_plan_data['skill_level_before'],
            skill_level_target=study_plan_data['skill_level_target'],
            duration_weeks=study_plan_data['duration_weeks'],
            weekly_hours=study_plan_data['weekly_hours'],
            topics=json.dumps(study_plan_data['weekly_schedule']),
            resources=json.dumps(study_plan_data['resource_recommendations']),
            is_active=True
        )
        db.session.add(study_plan)
        
        # Deactivate other study plans
        StudyPlan.query.filter_by(
            user_id=current_user.id,
            is_active=True
        ).filter(StudyPlan.id != study_plan.id).update({'is_active': False})
        
        db.session.commit()
        
        # Store study plan ID in session for display
        session['new_study_plan_id'] = study_plan.id
        
        return redirect(url_for('assessment_result', 
                              score=score_result['score'],
                              correct=score_result['correct'],
                              total=score_result['total']))
        
    except Exception as e:
        db.session.rollback()
        flash(f'Error saving assessment results: {str(e)}', 'danger')
        return redirect(url_for('dashboard'))

@app.route('/assessment/result')
@login_required
def assessment_result():
    """Display assessment results"""
    
    score = request.args.get('score', 0, type=float)
    correct = request.args.get('correct', 0, type=int)
    total = request.args.get('total', 0, type=int)
    
    # Get the newly created study plan
    study_plan_id = session.get('new_study_plan_id')
    study_plan = None
    study_plan_data = {}
    
    if study_plan_id:
        study_plan = StudyPlan.query.get(study_plan_id)
        if study_plan:
            try:
                study_plan_data = {
                    'weekly_schedule': json.loads(study_plan.topics),
                    'resources': json.loads(study_plan.resources)
                }
            except:
                study_plan_data = {'weekly_schedule': {}, 'resources': {}}
    
    # Determine skill level based on score
    skill_level = assessment_engine.determine_skill_level(score)
    
    # Get topic details for display
    topic_details = {}
    if study_plan_data.get('weekly_schedule'):
        for week, topics in study_plan_data['weekly_schedule'].items():
            topic_details[week] = []
            for topic_info in topics:
                topic = Topic.query.get(topic_info.get('topic_id'))
                if topic:
                    topic_info['full_title'] = topic.title
                    topic_info['description'] = topic.description
                    topic_info['category'] = topic.category.name if topic.category else 'General'
                    topic_details[week].append(topic_info)
    
    return render_template('assessment_result.html',
                         score=score,
                         correct=correct,
                         total=total,
                         skill_level=skill_level,
                         study_plan=study_plan,
                         topic_details=topic_details,
                         study_plan_data=study_plan_data)

@app.route('/study-plan/<int:plan_id>')
@login_required
def view_study_plan(plan_id):
    """View study plan details"""
    
    study_plan = StudyPlan.query.get_or_404(plan_id)
    
    # Ensure user owns this study plan
    if study_plan.user_id != current_user.id:
        flash('Access denied!', 'danger')
        return redirect(url_for('dashboard'))
    
    # Parse study plan data
    try:
        study_plan_data = {
            'weekly_schedule': json.loads(study_plan.topics),
            'resources': json.loads(study_plan.resources)
        }
    except:
        study_plan_data = {'weekly_schedule': {}, 'resources': {}}
    
    # Get topic details for display
    topic_details = {}
    if study_plan_data.get('weekly_schedule'):
        for week, topics in study_plan_data['weekly_schedule'].items():
            topic_details[week] = []
            for topic_info in topics:
                topic = Topic.query.get(topic_info.get('topic_id'))
                if topic:
                    topic_info['full_title'] = topic.title
                    topic_info['description'] = topic.description
                    topic_info['category'] = topic.category.name if topic.category else 'General'
                    topic_details[week].append(topic_info)
    
    return render_template('study_plan.html',
                         study_plan=study_plan,
                         topic_details=topic_details,
                         study_plan_data=study_plan_data)

@app.route('/study-plan/start/<int:plan_id>')
@login_required
def start_study_plan(plan_id):
    """Start following a study plan"""
    
    study_plan = StudyPlan.query.get_or_404(plan_id)
    
    # Ensure user owns this study plan
    if study_plan.user_id != current_user.id:
        flash('Access denied!', 'danger')
        return redirect(url_for('dashboard'))
    
    try:
        # Activate this study plan
        StudyPlan.query.filter_by(
            user_id=current_user.id,
            is_active=True
        ).update({'is_active': False})
        
        study_plan.is_active = True
        db.session.commit()
        
        flash(f'Started study plan: {study_plan.name}', 'success')
    except Exception as e:
        db.session.rollback()
        flash(f'Error starting study plan: {str(e)}', 'danger')
    
    return redirect(url_for('dashboard'))

@app.route('/learn')
@login_required
def learn():
    """Learning page"""
    
    # Get active study plan
    active_study_plan = StudyPlan.query.filter_by(
        user_id=current_user.id,
        is_active=True
    ).first()
    
    if not active_study_plan:
        flash('No active study plan. Please create or select one first.', 'warning')
        return redirect(url_for('assessment_setup'))
    
    # Parse study plan data
    try:
        weekly_schedule = json.loads(active_study_plan.topics)
    except:
        weekly_schedule = {}
    
    # Get current week (simplified - could be based on start date)
    current_week = list(weekly_schedule.keys())[0] if weekly_schedule else "Week 1"
    
    # Get topics for current week
    current_topics = weekly_schedule.get(current_week, [])
    
    # Get topic details and resources
    topic_data = []
    for topic_info in current_topics:
        topic_id = topic_info.get('topic_id')
        if topic_id:
            topic = Topic.query.get(topic_id)
            if topic:
                # Get resources for this topic
                resources = Resource.query.filter_by(topic_id=topic.id).limit(3).all()
                
                # Get user's progress for this topic
                progress = Progress.query.filter_by(
                    user_id=current_user.id,
                    topic_id=topic.id
                ).first()
                
                topic_data.append({
                    'id': topic.id,
                    'title': topic.title,
                    'description': topic.description,
                    'difficulty': topic.difficulty,
                    'estimated_time': topic.estimated_time,
                    'resources': resources,
                    'progress': progress
                })
    
    return render_template('learn.html',
                         study_plan=active_study_plan,
                         current_week=current_week,
                         topics=topic_data)

@app.route('/topic/complete/<int:topic_id>', methods=['POST'])
@login_required
def complete_topic(topic_id):
    """Mark topic as completed"""
    
    topic = Topic.query.get_or_404(topic_id)
    
    # Get or create progress record
    progress = Progress.query.filter_by(
        user_id=current_user.id,
        topic_id=topic_id
    ).first()
    
    if not progress:
        progress = Progress(
            user_id=current_user.id,
            topic_id=topic_id,
            started_at=datetime.utcnow()
        )
        db.session.add(progress)
    
    try:
        # Update progress
        progress.status = 'completed'
        progress.confidence_score = float(request.form.get('confidence', 80))
        progress.completed_at = datetime.utcnow()
        progress.time_spent = int(request.form.get('time_spent', topic.estimated_time))
        
        # Update user's total study time
        current_user.total_study_time += progress.time_spent
        
        # Add points for completion
        current_user.add_points(10)
        
        db.session.commit()
        
        flash('Topic marked as completed! +10 points', 'success')
    except Exception as e:
        db.session.rollback()
        flash(f'Error completing topic: {str(e)}', 'danger')
    
    return redirect(url_for('learn'))

@app.route('/progress')
@login_required
def progress_tracking():
    """Progress tracking with visualizations"""
    
    # Get user's progress data
    progress_records = Progress.query.filter_by(
        user_id=current_user.id
    ).order_by(Progress.completed_at).all()
    
    # Get assessment history
    assessments = Assessment.query.filter_by(
        user_id=current_user.id
    ).order_by(Assessment.taken_at).all()
    
    # Prepare data for visualization
    progress_data = []
    for assessment in assessments:
        progress_data.append({
            'date': assessment.taken_at.strftime('%Y-%m-%d'),
            'score': assessment.score,
            'completed': True
        })
    
    # Calculate skill levels
    skill_levels = {
        'Programming': current_user.last_assessment_score or 0,
        'Problem Solving': min(100, (current_user.last_assessment_score or 0) + 10),
        'Theory': min(100, (current_user.last_assessment_score or 0) - 5),
        'Practical': min(100, (current_user.last_assessment_score or 0) + 5)
    }
    
    # Create visualizations
    visualizer = ProgressVisualizer()
    
    # Progress chart
    progress_chart = None
    if len(progress_data) > 1:
        progress_chart = visualizer.create_progress_chart(progress_data)
    
    # Skill chart
    skill_chart = visualizer.create_skill_chart(skill_levels)
    
    # Calculate statistics
    total_study_hours = current_user.total_study_time / 60
    completion_rate = (Progress.query.filter_by(
        user_id=current_user.id,
        status='completed'
    ).count() / max(1, Progress.query.filter_by(user_id=current_user.id).count())) * 100
    
    return render_template('progress.html',
                         progress_data=progress_data,
                         skill_levels=skill_levels,
                         progress_chart=progress_chart,
                         skill_chart=skill_chart,
                         total_study_hours=total_study_hours,
                         completion_rate=completion_rate,
                         streak_days=current_user.streak_days,
                         points=current_user.points)

@app.route('/resources')
@login_required
def resources():
    """Learning resources page"""
    
    # Get user's preferred categories
    preferred_categories = current_user.get_preferred_categories()
    
    # Get resources for preferred categories
    recommended_resources = []
    if preferred_categories:
        for category_name in preferred_categories[:3]:  # Limit to 3 categories
            category = Category.query.filter_by(name=category_name).first()
            if category:
                # Get topics in this category
                topics = Topic.query.filter_by(category_id=category.id).limit(3).all()
                for topic in topics:
                    resources = Resource.query.filter_by(topic_id=topic.id).limit(2).all()
                    for resource in resources:
                        recommended_resources.append({
                            'resource': resource,
                            'topic': topic,
                            'category': category
                        })
    
    # If no preferred categories, show general resources
    if not recommended_resources:
        resources = Resource.query.limit(12).all()
        for resource in resources:
            topic = Topic.query.get(resource.topic_id)
            category = Category.query.get(topic.category_id) if topic else None
            recommended_resources.append({
                'resource': resource,
                'topic': topic,
                'category': category
            })
    
    return render_template('resources.html',
                         resources=recommended_resources)

@app.route('/reset-database')
def reset_database():
    """Reset database (for development only)"""
    if app.debug:  # Only allow in debug mode
        try:
            db.drop_all()
            db.create_all()
            create_sample_data()
            return jsonify({'message': 'Database reset successfully!'}), 200
        except Exception as e:
            return jsonify({'error': str(e)}), 500
    return jsonify({'error': 'Not allowed in production'}), 403

# ============================================================================
# TEMPLATE CREATION (FIXED FOR WINDOWS ENCODING)
# ============================================================================

def create_templates():
    """Create HTML templates with proper encoding for Windows"""
    
    os.makedirs('templates', exist_ok=True)
    
    # Base template (without problematic emojis)
    base_html = '''<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>AI Learning Path - {% block title %}Home{% endblock %}</title>
    <link href="https://cdn.jsdelivr.net/npm/bootstrap@5.1.3/dist/css/bootstrap.min.css" rel="stylesheet">
    <link href="https://cdnjs.cloudflare.com/ajax/libs/font-awesome/6.0.0/css/all.min.css" rel="stylesheet">
    <style>
        body {
            background: #f8f9fa;
            font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
        }
        .navbar {
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            box-shadow: 0 2px 10px rgba(0,0,0,0.1);
        }
        .navbar-brand, .nav-link {
            color: white !important;
        }
        .card {
            border-radius: 10px;
            box-shadow: 0 4px 6px rgba(0,0,0,0.1);
            margin-bottom: 20px;
            border: none;
        }
        .btn-primary {
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            border: none;
        }
        .progress-bar {
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        }
        .assessment-question {
            background: white;
            border-radius: 8px;
            padding: 20px;
            margin-bottom: 15px;
            border-left: 4px solid #667eea;
        }
        .study-plan-card {
            border: 2px solid #667eea;
            border-radius: 10px;
            transition: transform 0.3s;
        }
        .study-plan-card:hover {
            transform: translateY(-5px);
        }
        .skill-level {
            display: inline-block;
            padding: 5px 15px;
            border-radius: 20px;
            font-weight: bold;
        }
        .level-beginner { background: #d4edda; color: #155724; }
        .level-intermediate { background: #fff3cd; color: #856404; }
        .level-advanced { background: #cce5ff; color: #004085; }
        .level-expert { background: #f8d7da; color: #721c24; }
        .resource-card {
            border: 1px solid #dee2e6;
            border-radius: 8px;
            padding: 15px;
            margin-bottom: 10px;
            background: white;
        }
        .chart-container {
            background: white;
            border-radius: 10px;
            padding: 20px;
            margin-bottom: 20px;
        }
    </style>
</head>
<body>
    <nav class="navbar navbar-expand-lg navbar-dark">
        <div class="container">
            <a class="navbar-brand fw-bold" href="{{ url_for('index') }}">
                <i class="fas fa-robot me-2"></i>AI Learning Path
            </a>
            <button class="navbar-toggler" type="button" data-bs-toggle="collapse" data-bs-target="#navbarNav">
                <span class="navbar-toggler-icon"></span>
            </button>
            <div class="collapse navbar-collapse" id="navbarNav">
                {% if current_user.is_authenticated %}
                <ul class="navbar-nav ms-auto">
                    <li class="nav-item">
                        <a class="nav-link" href="{{ url_for('dashboard') }}">
                            <i class="fas fa-tachometer-alt"></i> Dashboard
                        </a>
                    </li>
                    <li class="nav-item">
                        <a class="nav-link" href="{{ url_for('assessment_setup') }}">
                            <i class="fas fa-clipboard-check"></i> Assessment
                        </a>
                    </li>
                    <li class="nav-item">
                        <a class="nav-link" href="{{ url_for('learn') }}">
                            <i class="fas fa-book"></i> Learn
                        </a>
                    </li>
                    <li class="nav-item">
                        <a class="nav-link" href="{{ url_for('resources') }}">
                            <i class="fas fa-book-open"></i> Resources
                        </a>
                    </li>
                    <li class="nav-item">
                        <a class="nav-link" href="{{ url_for('progress_tracking') }}">
                            <i class="fas fa-chart-line"></i> Progress
                        </a>
                    </li>
                    <li class="nav-item dropdown">
                        <a class="nav-link dropdown-toggle" href="#" id="userDropdown" role="button" data-bs-toggle="dropdown">
                            <i class="fas fa-user"></i> {{ current_user.username }}
                        </a>
                        <ul class="dropdown-menu">
                            <li><a class="dropdown-item" href="{{ url_for('profile') }}">Profile</a></li>
                            <li><hr class="dropdown-divider"></li>
                            <li><a class="dropdown-item" href="{{ url_for('logout') }}">Logout</a></li>
                        </ul>
                    </li>
                </ul>
                {% endif %}
            </div>
        </div>
    </nav>

    <div class="container py-4">
        {% with messages = get_flashed_messages(with_categories=true) %}
            {% if messages %}
                {% for category, message in messages %}
                    <div class="alert alert-{{ 'success' if category == 'success' else 'danger' if category == 'danger' else 'warning' }} alert-dismissible fade show">
                        {{ message }}
                        <button type="button" class="btn-close" data-bs-dismiss="alert"></button>
                    </div>
                {% endfor %}
            {% endif %}
        {% endwith %}

        {% block content %}{% endblock %}
    </div>

    <script src="https://cdn.jsdelivr.net/npm/bootstrap@5.1.3/dist/js/bootstrap.bundle.min.js"></script>
    {% block scripts %}{% endblock %}
</body>
</html>'''
    
    # Save all templates with proper encoding
    templates = {
        'base.html': base_html,
        'index.html': '''
{% extends "base.html" %}
{% block title %}Home{% endblock %}
{% block content %}
<div class="row justify-content-center align-items-center" style="min-height: 80vh;">
    <div class="col-md-8 text-center">
        <h1 class="display-4 fw-bold mb-4">AI-Powered Personalized Learning</h1>
        <p class="lead mb-5">Get a customized learning path based on your current skills and goals with intelligent assessment and progress tracking.</p>
        
        {% if not current_user.is_authenticated %}
        <div class="d-grid gap-3 d-sm-flex justify-content-sm-center">
            <a href="{{ url_for('register') }}" class="btn btn-primary btn-lg px-4">
                <i class="fas fa-user-plus"></i> Get Started Free
            </a>
            <a href="{{ url_for('login') }}" class="btn btn-outline-primary btn-lg px-4">
                <i class="fas fa-sign-in-alt"></i> Login
            </a>
        </div>
        {% else %}
        <a href="{{ url_for('dashboard') }}" class="btn btn-primary btn-lg px-4">
            <i class="fas fa-tachometer-alt"></i> Go to Dashboard
        </a>
        {% endif %}
    </div>
</div>
{% endblock %}
        ''',
        'login.html': '''
{% extends "base.html" %}
{% block title %}Login{% endblock %}
{% block content %}
<div class="row justify-content-center">
    <div class="col-md-6">
        <div class="card">
            <div class="card-body">
                <h2 class="text-center mb-4">Login</h2>
                <form method="POST" action="{{ url_for('login') }}">
                    <div class="mb-3">
                        <label class="form-label">Username</label>
                        <input type="text" class="form-control" name="username" required>
                    </div>
                    <div class="mb-3">
                        <label class="form-label">Password</label>
                        <input type="password" class="form-control" name="password" required>
                    </div>
                    <div class="mb-3 form-check">
                        <input type="checkbox" class="form-check-input" name="remember">
                        <label class="form-check-label">Remember me</label>
                    </div>
                    <div class="d-grid">
                        <button type="submit" class="btn btn-primary">Login</button>
                    </div>
                    <div class="text-center mt-3">
                        <p>Don't have an account? <a href="{{ url_for('register') }}">Register here</a></p>
                    </div>
                </form>
            </div>
        </div>
    </div>
</div>
{% endblock %}
        ''',
        'register.html': '''
{% extends "base.html" %}
{% block title %}Register{% endblock %}
{% block content %}
<div class="row justify-content-center">
    <div class="col-md-6">
        <div class="card">
            <div class="card-body">
                <h2 class="text-center mb-4">Register</h2>
                <form method="POST" action="{{ url_for('register') }}">
                    <div class="mb-3">
                        <label class="form-label">Username</label>
                        <input type="text" class="form-control" name="username" required>
                    </div>
                    <div class="mb-3">
                        <label class="form-label">Email</label>
                        <input type="email" class="form-control" name="email" required>
                    </div>
                    <div class="mb-3">
                        <label class="form-label">Password</label>
                        <input type="password" class="form-control" name="password" required>
                    </div>
                    <div class="mb-3">
                        <label class="form-label">Confirm Password</label>
                        <input type="password" class="form-control" name="confirm_password" required>
                    </div>
                    <div class="d-grid">
                        <button type="submit" class="btn btn-primary">Register</button>
                    </div>
                    <div class="text-center mt-3">
                        <p>Already have an account? <a href="{{ url_for('login') }}">Login here</a></p>
                    </div>
                </form>
            </div>
        </div>
    </div>
</div>
{% endblock %}
        ''',
        'profile.html': '''
{% extends "base.html" %}
{% block title %}Profile{% endblock %}
{% block content %}
<div class="row">
    <div class="col-md-8">
        <div class="card">
            <div class="card-body">
                <h3>Profile Settings</h3>
                <form method="POST" action="{{ url_for('profile') }}">
                    <div class="mb-3">
                        <label class="form-label">Full Name</label>
                        <input type="text" class="form-control" name="full_name" 
                               value="{{ current_user.full_name or '' }}">
                    </div>
                    <div class="mb-3">
                        <label class="form-label">Education Level</label>
                        <select class="form-select" name="education_level">
                            <option value="">Select Level</option>
                            <option value="High School" {% if current_user.education_level == 'High School' %}selected{% endif %}>High School</option>
                            <option value="Bachelor" {% if current_user.education_level == 'Bachelor' %}selected{% endif %}>Bachelor's Degree</option>
                            <option value="Master" {% if current_user.education_level == 'Master' %}selected{% endif %}>Master's Degree</option>
                            <option value="PhD" {% if current_user.education_level == 'PhD' %}selected{% endif %}>PhD</option>
                        </select>
                    </div>
                    <div class="mb-3">
                        <label class="form-label">Learning Style</label>
                        <select class="form-select" name="learning_style">
                            <option value="">Select Style</option>
                            <option value="visual" {% if current_user.learning_style == 'visual' %}selected{% endif %}>Visual</option>
                            <option value="auditory" {% if current_user.learning_style == 'auditory' %}selected{% endif %}>Auditory</option>
                            <option value="reading" {% if current_user.learning_style == 'reading' %}selected{% endif %}>Reading/Writing</option>
                            <option value="kinesthetic" {% if current_user.learning_style == 'kinesthetic' %}selected{% endif %}>Kinesthetic</option>
                        </select>
                    </div>
                    <div class="row mb-3">
                        <div class="col-md-6">
                            <label class="form-label">Current Skill Level</label>
                            <select class="form-select" name="current_skill_level">
                                {% for level in difficulty_levels %}
                                <option value="{{ level }}" 
                                        {% if current_user.current_skill_level == level %}selected{% endif %}>
                                    {{ level }}
                                </option>
                                {% endfor %}
                            </select>
                        </div>
                        <div class="col-md-6">
                            <label class="form-label">Target Skill Level</label>
                            <select class="form-select" name="target_skill_level">
                                {% for level in difficulty_levels %}
                                <option value="{{ level }}" 
                                        {% if current_user.target_skill_level == level %}selected{% endif %}>
                                    {{ level }}
                                </option>
                                {% endfor %}
                            </select>
                        </div>
                    </div>
                    <div class="mb-3">
                        <label class="form-label">Daily Study Time (minutes)</label>
                        <input type="number" class="form-control" name="daily_study_time" 
                               value="{{ current_user.daily_study_time or 60 }}" min="15" max="480">
                    </div>
                    <div class="mb-3">
                        <label class="form-label">Learning Goals</label>
                        <textarea class="form-control" name="learning_goals" rows="3">{{ current_user.learning_goals or '' }}</textarea>
                    </div>
                    <div class="mb-3">
                        <label class="form-label">Preferred Categories</label>
                        <div class="row">
                            {% for category in categories %}
                            <div class="col-md-6">
                                <div class="form-check">
                                    <input class="form-check-input" type="checkbox" name="preferred_categories" 
                                           value="{{ category }}" id="{{ category|replace(' ', '_') }}"
                                           {% if category in (current_user.get_preferred_categories() or []) %}checked{% endif %}>
                                    <label class="form-check-label" for="{{ category|replace(' ', '_') }}">
                                        {{ category }}
                                    </label>
                                </div>
                            </div>
                            {% endfor %}
                        </div>
                    </div>
                    <button type="submit" class="btn btn-primary">Update Profile</button>
                </form>
            </div>
        </div>
    </div>
    <div class="col-md-4">
        <div class="card">
            <div class="card-body text-center">
                <i class="fas fa-user-circle fa-5x text-primary mb-3"></i>
                <h4>{{ current_user.username }}</h4>
                <p class="text-muted">{{ current_user.email }}</p>
                <div class="mt-3">
                    <p><strong>Current Skill:</strong> 
                        {% if current_user.current_skill_level %}
                        <span class="skill-level level-{{ current_user.current_skill_level|lower }}">
                            {{ current_user.current_skill_level }}
                        </span>
                        {% else %}
                        Not set
                        {% endif %}
                    </p>
                    <p><strong>Target Skill:</strong> 
                        {% if current_user.target_skill_level %}
                        <span class="skill-level level-{{ current_user.target_skill_level|lower }}">
                            {{ current_user.target_skill_level }}
                        </span>
                        {% else %}
                        Not set
                        {% endif %}
                    </p>
                    <p><strong>Last Assessment:</strong> 
                        {% if current_user.last_assessment_score %}
                        {{ "%.1f"|format(current_user.last_assessment_score) }}%
                        {% else %}
                        Not taken
                        {% endif %}
                    </p>
                    <p><strong>Points:</strong> {{ current_user.points }}</p>
                    <p><strong>Streak:</strong> {{ current_user.streak_days }} days</p>
                </div>
            </div>
        </div>
    </div>
</div>
{% endblock %}
        ''',
        'dashboard.html': '''{% extends "base.html" %}
{% block title %}Dashboard{% endblock %}
{% block content %}
<div class="row">
    <div class="col-md-8">
        <div class="card">
            <div class="card-body">
                <h3 class="card-title">Welcome back, {{ current_user.username }}!</h3>
                <p class="text-muted">Track your learning journey and continue where you left off.</p>
                
                <!-- Stats Overview -->
                <div class="row mb-4">
                    <div class="col-md-3 text-center">
                        <div class="display-6 text-primary">{{ progress_stats.completed_topics }}</div>
                        <div class="text-muted">Topics Completed</div>
                    </div>
                    <div class="col-md-3 text-center">
                        <div class="display-6 text-success">{{ "%.1f"|format(progress_stats.avg_confidence) }}%</div>
                        <div class="text-muted">Avg Confidence</div>
                    </div>
                    <div class="col-md-3 text-center">
                        <div class="display-6 text-warning">{{ current_user.streak_days }}</div>
                        <div class="text-muted">Day Streak</div>
                    </div>
                    <div class="col-md-3 text-center">
                        <div class="display-6 text-info">{{ current_user.points }}</div>
                        <div class="text-muted">Points</div>
                    </div>
                </div>
                
                <!-- Skill Level -->
                {% if current_user.current_skill_level %}
                <div class="alert alert-info">
                    <h5><i class="fas fa-graduation-cap"></i> Current Skill Level</h5>
                    <span class="skill-level level-{{ current_user.current_skill_level|lower }}">
                        {{ current_user.current_skill_level }}
                    </span>
                    {% if current_user.target_skill_level %}
                    <span class="ms-3">
                        <i class="fas fa-arrow-right"></i> Target: 
                        <span class="skill-level level-{{ current_user.target_skill_level|lower }}">
                            {{ current_user.target_skill_level }}
                        </span>
                    </span>
                    {% endif %}
                    {% if current_user.last_assessment_score %}
                    <span class="ms-3">
                        Last Assessment: {{ "%.1f"|format(current_user.last_assessment_score) }}%
                    </span>
                    {% endif %}
                </div>
                {% endif %}
                
                <!-- Active Study Plan -->
                {% if active_study_plan %}
                <div class="card study-plan-card">
                    <div class="card-body">
                        <h5 class="card-title">Active Study Plan</h5>
                        <h6>{{ active_study_plan.name }}</h6>
                        <p class="text-muted">{{ active_study_plan.description }}</p>
                        <div class="row">
                            <div class="col-md-4">
                                <small>Duration</small>
                                <p class="fw-bold">{{ active_study_plan.duration_weeks }} weeks</p>
                            </div>
                            <div class="col-md-4">
                                <small>Weekly Hours</small>
                                <p class="fw-bold">{{ active_study_plan.weekly_hours }} hours</p>
                            </div>
                            <div class="col-md-4">
                                <small>Progress</small>
                                <div class="progress">
                                    <div class="progress-bar" style="width: {{ active_study_plan.progress }}%">
                                        {{ "%.1f"|format(active_study_plan.progress) }}%
                                    </div>
                                </div>
                            </div>
                        </div>
                        <a href="{{ url_for('view_study_plan', plan_id=active_study_plan.id) }}" class="btn btn-primary mt-2">
                            <i class="fas fa-eye"></i> View Plan
                        </a>
                        <a href="{{ url_for('learn') }}" class="btn btn-success mt-2 ms-2">
                            <i class="fas fa-play"></i> Continue Learning
                        </a>
                    </div>
                </div>
                {% else %}
                <div class="text-center py-4">
                    <i class="fas fa-clipboard-list fa-3x text-muted mb-3"></i>
                    <h5>No Active Study Plan</h5>
                    <p class="text-muted">Take an assessment to get a personalized study plan.</p>
                    <a href="{{ url_for('assessment_setup') }}" class="btn btn-primary">
                        <i class="fas fa-play-circle"></i> Start Assessment
                    </a>
                </div>
                {% endif %}
            </div>
        </div>
        
        <!-- Recent Progress -->
        <div class="card mt-4">
            <div class="card-body">
                <h5 class="card-title">Recent Progress</h5>
                {% if recent_progress %}
                <div class="list-group">
                    {% for progress in recent_progress %}
                    <div class="list-group-item">
                        <div class="d-flex justify-content-between align-items-center">
                            <div>
                                <h6 class="mb-1">{{ progress.topic.title if progress.topic else 'Topic' }}</h6>
                                <small class="text-muted">
                                    {{ progress.updated_at.strftime('%b %d, %Y') }}
                                </small>
                            </div>
                            <div class="text-end">
                                <span class="badge bg-{{ 'success' if progress.status == 'completed' else 'warning' }}">
                                    {{ progress.status|title }}
                                </span>
                                <div class="mt-1">
                                    <small>{{ progress.confidence_score }}% confidence</small>
                                </div>
                            </div>
                        </div>
                    </div>
                    {% endfor %}
                </div>
                {% else %}
                <p class="text-muted text-center py-3">No recent progress. Start learning!</p>
                {% endif %}
            </div>
        </div>
    </div>
    
    <!-- Sidebar -->
    <div class="col-md-4">
        <!-- Quick Actions -->
        <div class="card">
            <div class="card-body">
                <h5 class="card-title">Quick Actions</h5>
                <div class="d-grid gap-2">
                    <a href="{{ url_for('assessment_setup') }}" class="btn btn-outline-primary">
                        <i class="fas fa-clipboard-check"></i> Take Assessment
                    </a>
                    <a href="{{ url_for('learn') }}" class="btn btn-outline-success">
                        <i class="fas fa-book"></i> Continue Learning
                    </a>
                    <a href="{{ url_for('resources') }}" class="btn btn-outline-info">
                        <i class="fas fa-book-open"></i> Browse Resources
                    </a>
                    <a href="{{ url_for('progress_tracking') }}" class="btn btn-outline-warning">
                        <i class="fas fa-chart-line"></i> View Progress
                    </a>
                </div>
            </div>
        </div>
        
        <!-- Recent Assessments -->
        {% if recent_assessments %}
        <div class="card mt-4">
            <div class="card-body">
                <h5 class="card-title">Recent Assessments</h5>
                {% for assessment in recent_assessments %}
                <div class="mb-3 pb-3 border-bottom">
                    <div class="d-flex justify-content-between">
                        <strong>{{ "%.1f"|format(assessment.score) }}%</strong>
                        <small class="text-muted">{{ assessment.taken_at.strftime('%b %d') }}</small>
                    </div>
                    <div class="d-flex justify-content-between mt-1">
                        <small>{{ assessment.correct_answers }}/{{ assessment.total_questions }} correct</small>
                        {% if assessment.skill_level_after %}
                        <span class="badge bg-secondary">{{ assessment.skill_level_after }}</span>
                        {% endif %}
                    </div>
                </div>
                {% endfor %}
            </div>
        </div>
        {% endif %}
        
        <!-- Achievement -->
        <div class="card mt-4">
            <div class="card-body text-center">
                <i class="fas fa-trophy fa-3x text-warning mb-3"></i>
                <h5>{{ current_user.points }} Points</h5>
                <p class="text-muted">Keep learning to earn more points!</p>
                <div class="mt-3">
                    <div class="d-flex justify-content-between">
                        <span>Current Streak</span>
                        <strong>{{ current_user.streak_days }} days</strong>
                    </div>
                    <div class="d-flex justify-content-between mt-2">
                        <span>Study Time</span>
                        <strong>{{ (current_user.total_study_time/60)|round(1) }} hours</strong>
                    </div>
                </div>
            </div>
        </div>
    </div>
</div>
{% endblock %}''',
        'assessment_setup.html': '''{% extends "base.html" %}
{% block title %}Assessment Setup{% endblock %}
{% block content %}
<div class="row justify-content-center">
    <div class="col-md-8">
        <div class="card">
            <div class="card-body">
                <h2 class="text-center mb-4"><i class="fas fa-clipboard-list"></i> Skills Assessment Setup</h2>
                <p class="text-center text-muted mb-4">
                    Tell us about your current skills and goals to get a personalized assessment.
                </p>
                
                <form method="POST" action="{{ url_for('assessment_setup') }}">
                    <div class="row mb-4">
                        <div class="col-md-6">
                            <div class="mb-3">
                                <label class="form-label">Select Learning Category</label>
                                <select class="form-select" name="category" required>
                                    <option value="">Choose a category...</option>
                                    {% for category in categories %}
                                    <option value="{{ category }}">{{ category }}</option>
                                    {% endfor %}
                                </select>
                            </div>
                        </div>
                        <div class="col-md-6">
                            <div class="mb-3">
                                <label class="form-label">Daily Study Time (minutes)</label>
                                <input type="number" class="form-control" name="daily_study_time" 
                                       value="{{ current_user.daily_study_time or 60 }}" min="15" max="480">
                            </div>
                        </div>
                    </div>
                    
                    <div class="row mb-4">
                        <div class="col-md-6">
                            <div class="mb-3">
                                <label class="form-label">Current Skill Level</label>
                                <select class="form-select" name="current_level" required>
                                    {% for level in difficulty_levels %}
                                    <option value="{{ level }}" 
                                            {% if current_user.current_skill_level == level %}selected{% endif %}>
                                        {{ level }}
                                    </option>
                                    {% endfor %}
                                </select>
                                <small class="text-muted">Your current proficiency level</small>
                            </div>
                        </div>
                        <div class="col-md-6">
                            <div class="mb-3">
                                <label class="form-label">Target Skill Level</label>
                                <select class="form-select" name="target_level" required>
                                    {% for level in difficulty_levels %}
                                    <option value="{{ level }}" 
                                            {% if current_user.target_skill_level == level %}selected{% endif %}>
                                        {{ level }}
                                    </option>
                                    {% endfor %}
                                </select>
                                <small class="text-muted">What you want to achieve</small>
                            </div>
                        </div>
                    </div>
                    
                    <div class="mb-4">
                        <label class="form-label">Learning Goals (Optional)</label>
                        <textarea class="form-control" name="learning_goals" rows="3" 
                                  placeholder="What specific skills do you want to learn?">{{ current_user.learning_goals or '' }}</textarea>
                    </div>
                    
                    <div class="alert alert-info">
                        <h6><i class="fas fa-info-circle"></i> About the Assessment</h6>
                        <ul class="mb-0">
                            <li>10-15 questions based on your skill level and goals</li>
                            <li>Immediate results with detailed scoring</li>
                            <li>Personalized study plan based on your performance</li>
                            <li>Resource recommendations for targeted learning</li>
                        </ul>
                    </div>
                    
                    <div class="text-center mt-4">
                        <button type="submit" class="btn btn-primary btn-lg px-5">
                            <i class="fas fa-play-circle"></i> Start Assessment
                        </button>
                        <a href="{{ url_for('dashboard') }}" class="btn btn-outline-secondary btn-lg ms-2">
                            <i class="fas fa-arrow-left"></i> Back to Dashboard
                        </a>
                    </div>
                </form>
            </div>
        </div>
    </div>
</div>
{% endblock %}''',
        'take_assessment.html': '''{% extends "base.html" %}
{% block title %}Take Assessment{% endblock %}
{% block content %}
<div class="row">
    <div class="col-md-12">
        <div class="card">
            <div class="card-body">
                <h2 class="text-center mb-4"><i class="fas fa-pencil-alt"></i> Skills Assessment</h2>
                
                <div class="alert alert-info mb-4">
                    <div class="row">
                        <div class="col-md-4">
                            <strong>Category:</strong> {{ category }}
                        </div>
                        <div class="col-md-4">
                            <strong>Current Level:</strong> 
                            <span class="skill-level level-{{ current_level|lower }}">{{ current_level }}</span>
                        </div>
                        <div class="col-md-4">
                            <strong>Target Level:</strong> 
                            <span class="skill-level level-{{ target_level|lower }}">{{ target_level }}</span>
                        </div>
                    </div>
                </div>
                
                <form method="POST" action="{{ url_for('submit_assessment') }}">
                    {% for question in questions %}
                    <div class="assessment-question">
                        <h5>Question {{ loop.index }}: {{ question.question }}</h5>
                        <div class="mb-3">
                            {% for option in question.options %}
                            <div class="form-check mb-2">
                                <input class="form-check-input" type="radio" 
                                       name="question_{{ question.id }}" 
                                       id="q{{ question.id }}_{{ loop.index0 }}" 
                                       value="{{ loop.index0 }}" required>
                                <label class="form-check-label" for="q{{ question.id }}_{{ loop.index0 }}">
                                    {{ option }}
                                </label>
                            </div>
                            {% endfor %}
                        </div>
                        <small class="text-muted">
                            <i class="fas fa-star"></i> Points: {{ question.points }}
                        </small>
                    </div>
                    {% endfor %}
                    
                    <div class="text-center mt-4">
                        <button type="submit" class="btn btn-primary btn-lg px-5">
                            <i class="fas fa-paper-plane"></i> Submit Assessment
                        </button>
                        <p class="text-muted mt-2">
                            <i class="fas fa-info-circle"></i> You will receive immediate results and a personalized study plan.
                        </p>
                    </div>
                </form>
            </div>
        </div>
    </div>
</div>
{% endblock %}''',
        'assessment_result.html': '''{% extends "base.html" %}
{% block title %}Assessment Results{% endblock %}
{% block content %}
<div class="row">
    <div class="col-md-12">
        <div class="card">
            <div class="card-body">
                <h2 class="text-center mb-4"><i class="fas fa-chart-line"></i> Assessment Results</h2>
                
                <!-- Score Summary -->
                <div class="row text-center mb-4">
                    <div class="col-md-4">
                        <div class="display-4 text-primary">{{ "%.1f"|format(score) }}%</div>
                        <p class="text-muted">Overall Score</p>
                    </div>
                    <div class="col-md-4">
                        <div class="display-4 text-success">{{ correct }}/{{ total }}</div>
                        <p class="text-muted">Correct Answers</p>
                    </div>
                    <div class="col-md-4">
                        <div class="display-4">
                            <span class="skill-level level-{{ skill_level|lower }}">{{ skill_level }}</span>
                        </div>
                        <p class="text-muted">Skill Level</p>
                    </div>
                </div>
                
                <!-- Performance Feedback -->
                <div class="alert alert-{{ 'success' if score >= 70 else 'warning' if score >= 50 else 'danger' }}">
                    <h5><i class="fas fa-{{ 'trophy' if score >= 90 else 'star' if score >= 70 else 'lightbulb' }}"></i> 
                        {% if score >= 90 %}
                        Excellent! You have expert-level knowledge.
                        {% elif score >= 70 %}
                        Good job! You have a solid understanding.
                        {% elif score >= 50 %}
                        You're on the right track! Keep learning.
                        {% else %}
                        Don't worry! This is just the starting point.
                        {% endif %}
                    </h5>
                </div>
                
                <!-- Personalized Study Plan -->
                {% if study_plan %}
                <div class="card mt-4 study-plan-card">
                    <div class="card-body">
                        <h4 class="card-title"><i class="fas fa-calendar-alt"></i> Your Personalized Study Plan</h4>
                        <h5>{{ study_plan.name }}</h5>
                        <p class="text-muted">{{ study_plan.description }}</p>
                        
                        <div class="row mb-3">
                            <div class="col-md-3">
                                <small>Duration</small>
                                <p class="fw-bold">{{ study_plan.duration_weeks }} weeks</p>
                            </div>
                            <div class="col-md-3">
                                <small>Weekly Hours</small>
                                <p class="fw-bold">{{ study_plan.weekly_hours }} hours</p>
                            </div>
                            <div class="col-md-3">
                                <small>From</small>
                                <p class="fw-bold">
                                    <span class="skill-level level-{{ study_plan.skill_level_before|lower }}">
                                        {{ study_plan.skill_level_before }}
                                    </span>
                                </p>
                            </div>
                            <div class="col-md-3">
                                <small>To</small>
                                <p class="fw-bold">
                                    <span class="skill-level level-{{ study_plan.skill_level_target|lower }}">
                                        {{ study_plan.skill_level_target }}
                                    </span>
                                </p>
                            </div>
                        </div>
                        
                        <!-- Weekly Schedule -->
                        <h6 class="mt-4 mb-3">Weekly Learning Schedule:</h6>
                        {% for week, topics in topic_details.items() %}
                        <div class="card mb-3">
                            <div class="card-header bg-light">
                                <h6 class="mb-0">{{ week }}</h6>
                            </div>
                            <div class="card-body">
                                {% for topic in topics %}
                                <div class="mb-3 pb-3 border-bottom">
                                    <h6>{{ topic.full_title }}</h6>
                                    <p class="text-muted small mb-2">{{ topic.description }}</p>
                                    <div class="d-flex justify-content-between">
                                        <span class="badge bg-secondary">{{ topic.category }}</span>
                                        <span class="badge bg-{{ 'success' if topic.difficulty == 'Beginner' else 'warning' if topic.difficulty == 'Intermediate' else 'danger' }}">
                                            {{ topic.difficulty }}
                                        </span>
                                        <small class="text-muted">
                                            <i class="fas fa-clock"></i> {{ topic.estimated_time }} mins
                                        </small>
                                    </div>
                                    
                                    <!-- Resources -->
                                    {% if topic.topic_id in study_plan_data.resources %}
                                    <div class="mt-2">
                                        <small><strong>Resources:</strong></small>
                                        {% for resource in study_plan_data.resources[topic.topic_id] %}
                                        <div class="resource-card">
                                            <div class="d-flex justify-content-between align-items-center">
                                                <div>
                                                    <strong>{{ resource.title }}</strong>
                                                    <br>
                                                    <small class="text-muted">{{ resource.type|title }}</small>
                                                </div>
                                                <a href="{{ resource.url }}" target="_blank" class="btn btn-sm btn-outline-primary">
                                                    <i class="fas fa-external-link-alt"></i> Open
                                                </a>
                                            </div>
                                        </div>
                                        {% endfor %}
                                    </div>
                                    {% endif %}
                                </div>
                                {% endfor %}
                            </div>
                        </div>
                        {% endfor %}
                        
                        <div class="text-center mt-4">
                            <a href="{{ url_for('start_study_plan', plan_id=study_plan.id) }}" class="btn btn-primary btn-lg">
                                <i class="fas fa-play"></i> Start This Study Plan
                            </a>
                            <a href="{{ url_for('dashboard') }}" class="btn btn-outline-secondary btn-lg ms-2">
                                <i class="fas fa-tachometer-alt"></i> Go to Dashboard
                            </a>
                        </div>
                    </div>
                </div>
                {% endif %}
                
                <!-- Next Steps -->
                <div class="alert alert-info mt-4">
                    <h6><i class="fas fa-lightbulb"></i> Next Steps:</h6>
                    <ol class="mb-0">
                        <li>Start your study plan and follow the weekly schedule</li>
                        <li>Use the recommended resources for each topic</li>
                        <li>Track your progress in the Progress section</li>
                        <li>Re-take assessment after completing the plan to measure improvement</li>
                    </ol>
                </div>
            </div>
        </div>
    </div>
</div>
{% endblock %}''',
        'progress.html': '''{% extends "base.html" %}
{% block title %}Progress Tracking{% endblock %}
{% block content %}
<div class="row">
    <div class="col-md-12">
        <div class="card mb-4">
            <div class="card-body">
                <h2 class="card-title"><i class="fas fa-chart-line"></i> Progress Tracking</h2>
                <p class="text-muted">Monitor your learning journey and see your improvement over time.</p>
            </div>
        </div>
        
        <!-- Stats Overview -->
        <div class="row mb-4">
            <div class="col-md-3">
                <div class="card text-center">
                    <div class="card-body">
                        <div class="display-6 text-primary">{{ "%.1f"|format(completion_rate) }}%</div>
                        <p class="text-muted">Completion Rate</p>
                    </div>
                </div>
            </div>
            <div class="col-md-3">
                <div class="card text-center">
                    <div class="card-body">
                        <div class="display-6 text-success">{{ streak_days }}</div>
                        <p class="text-muted">Day Streak</p>
                    </div>
                </div>
            </div>
            <div class="col-md-3">
                <div class="card text-center">
                    <div class="card-body">
                        <div class="display-6 text-warning">{{ "%.1f"|format(total_study_hours) }}</div>
                        <p class="text-muted">Study Hours</p>
                    </div>
                </div>
            </div>
            <div class="col-md-3">
                <div class="card text-center">
                    <div class="card-body">
                        <div class="display-6 text-info">{{ points }}</div>
                        <p class="text-muted">Points Earned</p>
                    </div>
                </div>
            </div>
        </div>
        
        <!-- Progress Chart -->
        {% if progress_chart %}
        <div class="card mb-4">
            <div class="card-body">
                <h5 class="card-title">Learning Progress Over Time</h5>
                <div class="chart-container">
                    <img src="data:image/png;base64,{{ progress_chart }}" alt="Progress Chart" class="img-fluid">
                </div>
                <p class="text-muted mt-2">
                    <i class="fas fa-info-circle"></i> This chart shows your assessment scores over time. 
                    Green dots indicate completed assessments.
                </p>
            </div>
        </div>
        {% endif %}
        
        <!-- Skill Levels Chart -->
        <div class="card mb-4">
            <div class="card-body">
                <h5 class="card-title">Skill Proficiency Levels</h5>
                <div class="chart-container">
                    <img src="data:image/png;base64,{{ skill_chart }}" alt="Skill Chart" class="img-fluid">
                </div>
                <p class="text-muted mt-2">
                    <i class="fas fa-info-circle"></i> This shows your current proficiency in different skill areas.
                </p>
            </div>
        </div>
        
        <!-- Skill Levels Details -->
        <div class="card">
            <div class="card-body">
                <h5 class="card-title">Skill Level Details</h5>
                <div class="row">
                    {% for skill, level in skill_levels.items() %}
                    <div class="col-md-3 mb-3">
                        <div class="card">
                            <div class="card-body text-center">
                                <h6>{{ skill }}</h6>
                                <div class="progress mt-2" style="height: 20px;">
                                    <div class="progress-bar" style="width: {{ level }}%">
                                        {{ "%.0f"|format(level) }}%
                                    </div>
                                </div>
                                <small class="text-muted">
                                    {% if level >= 90 %}
                                    Expert
                                    {% elif level >= 70 %}
                                    Advanced
                                    {% elif level >= 50 %}
                                    Intermediate
                                    {% else %}
                                    Beginner
                                    {% endif %}
                                </small>
                            </div>
                        </div>
                    </div>
                    {% endfor %}
                </div>
            </div>
        </div>
    </div>
</div>
{% endblock %}''',
        'learn.html': '''{% extends "base.html" %}
{% block title %}Learn{% endblock %}
{% block content %}
<div class="row">
    <div class="col-md-12">
        <div class="card">
            <div class="card-body">
                <h2 class="card-title"><i class="fas fa-book"></i> Continue Learning</h2>
                
                {% if study_plan %}
                <div class="alert alert-info mb-4">
                    <h5>Active Study Plan: {{ study_plan.name }}</h5>
                    <p class="mb-0">{{ study_plan.description }}</p>
                </div>
                
                <h4 class="mb-3">{{ current_week }}</h4>
                
                {% if topics %}
                    {% for topic in topics %}
                    <div class="card mb-4">
                        <div class="card-body">
                            <div class="d-flex justify-content-between align-items-start mb-3">
                                <div>
                                    <h5>{{ topic.title }}</h5>
                                    <p class="text-muted">{{ topic.description }}</p>
                                </div>
                                <div class="text-end">
                                    <span class="badge bg-{{ 'success' if topic.difficulty == 'Beginner' else 'warning' if topic.difficulty == 'Intermediate' else 'danger' }}">
                                        {{ topic.difficulty }}
                                    </span>
                                    <br>
                                    <small class="text-muted">
                                        <i class="fas fa-clock"></i> {{ topic.estimated_time }} mins
                                    </small>
                                </div>
                            </div>
                            
                            <!-- Progress -->
                            {% if topic.progress %}
                            <div class="mb-3">
                                <small>Progress:</small>
                                <div class="progress" style="height: 20px;">
                                    <div class="progress-bar" style="width: {{ topic.progress.confidence_score }}%">
                                        {{ "%.1f"|format(topic.progress.confidence_score) }}%
                                    </div>
                                </div>
                                <div class="d-flex justify-content-between mt-1">
                                    <small>Status: 
                                        <span class="badge bg-{{ 'success' if topic.progress.status == 'completed' else 'warning' }}">
                                            {{ topic.progress.status|title }}
                                        </span>
                                    </small>
                                    <small>Time spent: {{ topic.progress.time_spent }} mins</small>
                                </div>
                            </div>
                            {% endif %}
                            
                            <!-- Resources -->
                            {% if topic.resources %}
                            <h6 class="mt-4">Recommended Resources:</h6>
                            <div class="row">
                                {% for resource in topic.resources %}
                                <div class="col-md-6 mb-2">
                                    <div class="resource-card">
                                        <h6>{{ resource.title }}</h6>
                                        <p class="text-muted small mb-2">{{ resource.description }}</p>
                                        <div class="d-flex justify-content-between align-items-center">
                                            <span class="badge bg-light text-dark">{{ resource.resource_type }}</span>
                                            <span class="text-muted">
                                                <i class="fas fa-clock"></i> {{ resource.duration }} mins
                                            </span>
                                        </div>
                                        <a href="{{ resource.url }}" target="_blank" class="btn btn-sm btn-primary mt-2">
                                            <i class="fas fa-external-link-alt"></i> Open Resource
                                        </a>
                                    </div>
                                </div>
                                {% endfor %}
                            </div>
                            {% endif %}
                            
                            <!-- Mark Complete Form -->
                            <form method="POST" action="{{ url_for('complete_topic', topic_id=topic.id) }}" class="mt-4">
                                <div class="row">
                                    <div class="col-md-6">
                                        <label class="form-label">Confidence Level (%)</label>
                                        <input type="number" class="form-control" name="confidence" 
                                               min="0" max="100" 
                                               value="{{ topic.progress.confidence_score if topic.progress else 0 }}" 
                                               required>
                                    </div>
                                    <div class="col-md-6">
                                        <label class="form-label">Time Spent (minutes)</label>
                                        <input type="number" class="form-control" name="time_spent" 
                                               min="1" value="{{ topic.estimated_time }}" required>
                                    </div>
                                </div>
                                <button type="submit" class="btn btn-success mt-3">
                                    <i class="fas fa-check"></i> Mark as Completed
                                </button>
                            </form>
                        </div>
                    </div>
                    {% endfor %}
                {% else %}
                <div class="text-center py-5">
                    <i class="fas fa-book-open fa-3x text-muted mb-3"></i>
                    <h5>No topics scheduled for this week</h5>
                    <p class="text-muted">Check back later or adjust your study plan.</p>
                </div>
                {% endif %}
                
                {% else %}
                <div class="text-center py-5">
                    <i class="fas fa-clipboard-list fa-3x text-muted mb-3"></i>
                    <h5>No Active Study Plan</h5>
                    <p class="text-muted">Take an assessment to get a personalized study plan.</p>
                    <a href="{{ url_for('assessment_setup') }}" class="btn btn-primary">
                        <i class="fas fa-play-circle"></i> Start Assessment
                    </a>
                </div>
                {% endif %}
            </div>
        </div>
    </div>
</div>
{% endblock %}''',
        'resources.html': '''{% extends "base.html" %}
{% block title %}Learning Resources{% endblock %}
{% block content %}
<div class="row">
    <div class="col-md-12">
        <div class="card mb-4">
            <div class="card-body">
                <h2 class="card-title"><i class="fas fa-book-open"></i> Learning Resources</h2>
                <p class="text-muted">Recommended resources based on your profile and goals.</p>
            </div>
        </div>
        
        {% if resources %}
        <div class="row">
            {% for item in resources %}
            <div class="col-md-6 mb-4">
                <div class="card h-100">
                    <div class="card-body">
                        <div class="d-flex justify-content-between align-items-start mb-2">
                            <div>
                                <h5>{{ item.resource.title }}</h5>
                                <small class="text-muted">
                                    {% if item.category %}
                                    <span class="badge bg-secondary">{{ item.category.name }}</span>
                                    {% endif %}
                                    {% if item.topic %}
                                    <span class="badge bg-light text-dark ms-1">{{ item.topic.title }}</span>
                                    {% endif %}
                                </small>
                            </div>
                            <span class="badge bg-light text-dark">{{ item.resource.resource_type }}</span>
                        </div>
                        
                        <p class="text-muted small mb-3">{{ item.resource.description }}</p>
                        
                        <div class="d-flex justify-content-between align-items-center">
                            <div>
                                {% if item.resource.duration %}
                                <small class="text-muted">
                                    <i class="fas fa-clock"></i> {{ item.resource.duration }} mins
                                </small>
                                {% endif %}
                                {% if item.resource.rating %}
                                <small class="text-muted ms-2">
                                    <i class="fas fa-star text-warning"></i> {{ item.resource.rating }}
                                </small>
                                {% endif %}
                            </div>
                            <a href="{{ item.resource.url }}" target="_blank" class="btn btn-sm btn-primary">
                                <i class="fas fa-external-link-alt"></i> Open
                            </a>
                        </div>
                    </div>
                </div>
            </div>
            {% endfor %}
        </div>
        {% else %}
        <div class="text-center py-5">
            <i class="fas fa-book fa-3x text-muted mb-3"></i>
            <h5>No Resources Available</h5>
            <p class="text-muted">Complete your profile and take an assessment to get personalized resources.</p>
            <a href="{{ url_for('assessment_setup') }}" class="btn btn-primary">
                <i class="fas fa-play-circle"></i> Start Assessment
            </a>
        </div>
        {% endif %}
    </div>
</div>
{% endblock %}'''
    }
    
    for filename, content in templates.items():
        # Save with UTF-8 encoding to handle Unicode properly
        with open(f'templates/{filename}', 'w', encoding='utf-8') as f:
            f.write(content)
    
    print("✅ Templates created successfully!")
    # ============================================================================
# MACHINE LEARNING ROUTES
# ============================================================================

@app.route('/ml/analytics')
@login_required
def ml_analytics():
    """ML Analytics Dashboard"""
    # Initialize predictor
    learning_predictor.initialize_model()
    
    # Create synthetic dataset for visualization
    X, y = learning_dataset.create_synthetic_dataset(n_samples=200)
    X_train, X_test, y_train, y_test = learning_dataset.prepare_for_training(X, y)
    
    # Train model if not trained
    if not learning_predictor.model.is_trained:
        learning_predictor.model.train(X_train, y_train)
    
    # Evaluate model
    metrics, y_pred = learning_predictor.model.evaluate(X_test, y_test)
    
    # Get feature importance
    feature_importance = learning_predictor.model.get_feature_importance(
        learning_dataset.feature_names
    )
    
    # Create visualizations
    metrics_chart = ml_evaluator.plot_metrics(metrics)
    predictions_chart = ml_evaluator.plot_predictions(y_test, y_pred)
    
    importance_chart = None
    if feature_importance:
        importance_values = list(feature_importance.values())
        feature_names = list(feature_importance.keys())
        importance_chart = ml_evaluator.plot_feature_importance(
            feature_names, importance_values
        )
    
    # Generate report
    report = ml_evaluator.generate_report(metrics, feature_importance)
    
    return render_template('ml_analytics.html',
                         metrics=metrics,
                         metrics_chart=metrics_chart,
                         predictions_chart=predictions_chart,
                         importance_chart=importance_chart,
                         report=report,
                         feature_names=learning_dataset.feature_names)

@app.route('/ml/predict')
@login_required
def ml_predict():
    """Get ML prediction for current user"""
    try:
        # Get user data
        user = current_user
        progress_records = Progress.query.filter_by(user_id=user.id).all()
        assessments = Assessment.query.filter_by(user_id=user.id).all()
        
        # Get personalized plan
        plan = learning_predictor.get_personalized_plan(
            user, progress_records, assessments
        )
        
        return jsonify({
            'success': True,
            'plan': plan,
            'user': {
                'name': user.username,
                'current_level': user.current_skill_level,
                'target_level': user.target_skill_level
            }
        })
    
    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500

@app.route('/ml/train', methods=['POST'])
@login_required
def train_model():
    """Retrain model with latest data"""
    if current_user.role != 'admin':
        return jsonify({'error': 'Admin access required'}), 403
    
    try:
        # Get all user data for training
        users = User.query.all()
        
        # Extract features from all users
        all_features = []
        all_targets = []
        
        for user in users:
            progress = Progress.query.filter_by(user_id=user.id).all()
            assessments = Assessment.query.filter_by(user_id=user.id).all()
            
            features = learning_dataset.extract_user_features(user, progress, assessments)
            # Flatten features
            all_features.append(features.flatten())
            
            # Calculate target (simplified)
            if assessments:
                target = np.mean([a.score for a in assessments]) / 100
            else:
                target = 0.5
            
            all_targets.append(target)
        
        # Convert to arrays
        if len(all_features) > 5:  # Need minimum samples
            X = np.array(all_features)
            y = np.array(all_targets)
            
            # Split and train
            from sklearn.model_selection import train_test_split
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=0.2, random_state=42
            )
            
            # Scale
            X_train_scaled = learning_dataset.scaler.fit_transform(X_train)
            X_test_scaled = learning_dataset.scaler.transform(X_test)
            
            # Train
            learning_predictor.model.train(X_train_scaled, y_train)
            
            # Evaluate
            metrics, _ = learning_predictor.model.evaluate(X_test_scaled, y_test)
            
            # Save
            learning_predictor.model.save()
            
            return jsonify({
                'success': True,
                'metrics': metrics,
                'samples': len(X_train)
            })
        else:
            return jsonify({
                'success': False,
                'error': 'Not enough data for training'
            })
    
    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500

# ============================================================================
# MAIN EXECUTION
# ============================================================================

if __name__ == '__main__':
    # Create necessary directories
    os.makedirs('templates', exist_ok=True)
    os.makedirs('static', exist_ok=True)
    os.makedirs('uploads', exist_ok=True)
    
    # Initialize database
    print("🔧 Initializing database...")
    init_database()
    
    # Create templates
    print("📝 Creating templates...")
    create_templates()
    
    print("\n" + "="*60)
    print("🚀 AI-POWERED PERSONALIZED LEARNING PATH GENERATOR")
    print("📊 Complete Version with All Requested Features")
    print("="*60)
    
    print("\n🎯 FEATURES IMPLEMENTED:")
    print("  1. ✅ Profile-based skills assessment")
    print("  2. ✅ 10-15 questions per assessment")
    print("  3. ✅ Score calculation and display")
    print("  4. ✅ Skill level determination")
    print("  5. ✅ Personalized study plan generation")
    print("  6. ✅ Resource recommendations (tutorials, videos, articles)")
    print("  7. ✅ Progress tracking with visualizations")
    print("  8. ✅ Weekly learning schedule")
    print("  9. ✅ Points and streak system")
    print("  10.✅ Interactive learning interface")
    
    print("\n📋 AVAILABLE ROUTES:")
    print("  • Home: http://localhost:5000/")
    print("  • Login: http://localhost:5000/login")
    print("  • Register: http://localhost:5000/register")
    print("  • Dashboard: http://localhost:5000/dashboard")
    print("  • Profile: http://localhost:5000/profile")
    print("  • Assessment Setup: http://localhost:5000/assessment/setup")
    print("  • Take Assessment: http://localhost:5000/assessment/take")
    print("  • Assessment Result: After completing assessment")
    print("  • Learn: http://localhost:5000/learn")
    print("  • Resources: http://localhost:5000/resources")
    print("  • Progress Tracking: http://localhost:5000/progress")
    
    print("\n👤 TEST CREDENTIALS:")
    print("  • Admin: username='admin', password='admin123'")
    print("  • Student: Register a new account")
    
    print("\n📝 HOW TO USE:")
    print("  1. Register/Login → Create account")
    print("  2. Complete Profile → Set current skill level and goals")
    print("  3. Take Assessment → 10-15 questions based on your level")
    print("  4. View Results → See score and get study plan")
    print("  5. Follow Study Plan → Weekly schedule with resources")
    print("  6. Track Progress → Visual charts and statistics")
    
    print("\n⚡ Starting server...")
    print("🌐 Server running on http://localhost:5000")
    print("\nPress Ctrl+C to stop the server")
    print("="*60 + "\n")
    
    # Run the application
    app.run(host='0.0.0.0', port=5000, debug=True)