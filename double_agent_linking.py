import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import openpyxl
import os
import json
from typing import Dict, Any, Optional, List
import io
import sys

# Import pour Groq et Mistral
try:
    from groq import Groq
    from mistralai import Mistral
    import requests
except ImportError:
    print("Installation des dépendances requises...")
    print("Veuillez exécuter: pip install pandas plotly openpyxl groq mistralai requests numpy")
    sys.exit(1)

class MistralConversationAgent:
    """Agent externe Mistral pour les conversations"""
    
    def __init__(self, api_key: str, agent_id: str):
        """
        Initialise l'agent de conversation Mistral
        
        Args:
            api_key: Clé API Mistral
            agent_id: ID de l'agent personnalisé créé sur la plateforme Mistral
        """
        self.api_key = api_key
        self.agent_id = agent_id
        self.client = Mistral(api_key=api_key)
        self.conversation_history = []
        
    def start_conversation(self, user_input: str) -> str:
        """
        Démarre ou continue une conversation avec l'agent Mistral
        
        Args:
            user_input: Message de l'utilisateur
            
        Returns:
            Réponse de l'agent Mistral
        """
        try:
            # Préparer les inputs pour la conversation
            inputs = [{"role": "user", "content": user_input}]
            
            # Démarrer ou continuer la conversation
            response = self.client.beta.conversations.start(
                agent_id=self.agent_id,
                inputs=inputs
            )
            
            # Extraire et retourner la réponse
            if hasattr(response, 'messages') and response.messages:
                assistant_message = response.messages[-1]
                if hasattr(assistant_message, 'content'):
                    return assistant_message.content
                elif isinstance(assistant_message, dict) and 'content' in assistant_message:
                    return assistant_message['content']
            
            return "Je n'ai pas reçu de réponse claire de l'agent Mistral."
            
        except Exception as e:
            return f"Erreur avec l'agent Mistral de conversation: {str(e)}"
    
    def clean_data_best_practices(self, prompt: str) -> str:
        """
        Consulte l'agent Mistral pour les bonnes pratiques de nettoyage
        Utilise l'agent de conversation pour des réponses plus naturelles
        """
        # Préparer un prompt spécifique pour le nettoyage de données
        enhanced_prompt = f"""
        En tant qu'expert en nettoyage de données, réponds à la question suivante:
        
        {prompt}
        
        Fournis des conseils pratiques, structurés et actionnables sur le nettoyage de données.
        Inclus des étapes spécifiques, des outils recommandés et des pièges à éviter.
        Sois concis mais complet dans ta réponse.
        """
        
        return self.start_conversation(enhanced_prompt)

class DataDashboardAgent:
    """Agent principal basé sur Groq pour la génération de tableaux de bord"""
    
    def __init__(self, groq_api_key: str, mistral_api_key: str, mistral_agent_id: str):
        """
        Initialise l'agent principal avec Groq et Mistral
        
        Args:
            groq_api_key: Clé API Groq
            mistral_api_key: Clé API Mistral
            mistral_agent_id: ID de l'agent Mistral personnalisé
        """
        self.groq_client = Groq(api_key=groq_api_key)
        self.mistral_agent = MistralConversationAgent(mistral_api_key, mistral_agent_id)
        self.data = None
        self.file_path = None
        self.dashboard_config = {
            'visualizations': {},
            'insights': '',
            'recommendations': ''
        }
        
    def load_excel_file(self, file_path: str) -> Dict[str, Any]:
        """Charge un fichier Excel et analyse sa structure"""
        try:
            self.file_path = file_path
            self.data = pd.read_excel(file_path)
            
            # Analyse des métadonnées
            info = {
                "filename": os.path.basename(file_path),
                "shape": self.data.shape,
                "columns": list(self.data.columns),
                "dtypes": self.data.dtypes.astype(str).to_dict(),
                "missing_values": self.data.isnull().sum().to_dict(),
                "numeric_columns": self.data.select_dtypes(include=[np.number]).columns.tolist(),
                "categorical_columns": self.data.select_dtypes(include=['object']).columns.tolist(),
                "datetime_columns": self.data.select_dtypes(include=['datetime']).columns.tolist(),
                "sample": self.data.head(3).to_dict('records')
            }
            
            return {"success": True, "data": info}
        except Exception as e:
            return {"success": False, "error": str(e)}
    
    def generate_dashboard(self, analysis_type: str = "comprehensive") -> Dict[str, Any]:
        """Génère un tableau de bord basé sur les données"""
        if self.data is None:
            return {"success": False, "error": "Aucune donnée chargée"}
        
        print("📊 Génération du tableau de bord en cours...")
        
        dashboard = {
            "summary_stats": self._generate_summary_statistics(),
            "visualizations": self._generate_visualizations(analysis_type),
            "insights": self._generate_ai_insights(),
            "recommendations": self._generate_recommendations(),
            "data_quality_report": self._generate_data_quality_report()
        }
        
        # Sauvegarde des configurations
        self.dashboard_config['visualizations'] = dashboard["visualizations"]
        self.dashboard_config['insights'] = dashboard["insights"]
        self.dashboard_config['recommendations'] = dashboard["recommendations"]
        
        return {"success": True, "dashboard": dashboard}
    
    def _generate_summary_statistics(self) -> Dict[str, Any]:
        """Génère des statistiques sommaires"""
        stats = {
            "basic_info": {
                "rows": len(self.data),
                "columns": len(self.data.columns),
                "memory_usage": self.data.memory_usage(deep=True).sum() / 1024**2,  # en MB
                "file_size": os.path.getsize(self.file_path) / 1024 if self.file_path else 0  # en KB
            },
            "numeric_stats": {},
            "categorical_stats": {},
            "missing_data": {
                "total_missing": self.data.isnull().sum().sum(),
                "columns_with_missing": self.data.columns[self.data.isnull().any()].tolist(),
                "missing_percentage": (self.data.isnull().sum().sum() / (len(self.data) * len(self.data.columns))) * 100 if len(self.data.columns) > 0 else 0
            },
            "duplicates": {
                "count": self.data.duplicated().sum(),
                "percentage": (self.data.duplicated().sum() / len(self.data)) * 100 if len(self.data) > 0 else 0
            }
        }
        
        # Statistiques pour les colonnes numériques
        numeric_cols = self.data.select_dtypes(include=[np.number]).columns
        for col in numeric_cols:
            stats["numeric_stats"][col] = {
                "mean": float(self.data[col].mean()) if not self.data[col].isnull().all() else None,
                "median": float(self.data[col].median()) if not self.data[col].isnull().all() else None,
                "std": float(self.data[col].std()) if not self.data[col].isnull().all() else None,
                "min": float(self.data[col].min()) if not self.data[col].isnull().all() else None,
                "max": float(self.data[col].max()) if not self.data[col].isnull().all() else None,
                "unique_values": self.data[col].nunique()
            }
        
        # Statistiques pour les colonnes catégorielles
        categorical_cols = self.data.select_dtypes(include=['object']).columns
        for col in categorical_cols:
            stats["categorical_stats"][col] = {
                "unique_values": self.data[col].nunique(),
                "top_value": self.data[col].mode().iloc[0] if not self.data[col].mode().empty else None,
                "top_frequency": int(self.data[col].value_counts().iloc[0]) if not self.data[col].value_counts().empty else 0
            }
        
        return stats
    
    def _generate_visualizations(self, analysis_type: str) -> Dict[str, Any]:
        """Génère différentes visualisations"""
        visualizations = {}
        
        try:
            # Histogrammes pour les colonnes numériques
            numeric_cols = self.data.select_dtypes(include=[np.number]).columns
            for i, col in enumerate(numeric_cols[:4]):  # Limite à 4 colonnes
                if self.data[col].nunique() > 1:  # Éviter les colonnes constantes
                    fig = px.histogram(
                        self.data, 
                        x=col, 
                        title=f"Distribution de {col}",
                        color_discrete_sequence=['#636EFA']
                    )
                    visualizations[f"histogram_{col}"] = {
                        "type": "histogram",
                        "title": f"Distribution de {col}",
                        "html": fig.to_html(full_html=False)
                    }
            
            # Matrice de corrélation si plusieurs colonnes numériques
            if len(numeric_cols) > 1:
                corr_matrix = self.data[numeric_cols].corr()
                fig = px.imshow(
                    corr_matrix, 
                    text_auto=True, 
                    title="Matrice de Corrélation",
                    color_continuous_scale='RdBu'
                )
                visualizations["correlation_matrix"] = {
                    "type": "correlation",
                    "title": "Matrice de Corrélation",
                    "html": fig.to_html(full_html=False)
                }
            
            # Graphique à barres pour les colonnes catégorielles
            categorical_cols = self.data.select_dtypes(include=['object']).columns
            for i, col in enumerate(categorical_cols[:3]):
                if self.data[col].nunique() <= 20:  # Limiter aux colonnes avec peu de valeurs uniques
                    value_counts = self.data[col].value_counts().head(10)
                    fig = px.bar(
                        x=value_counts.index, 
                        y=value_counts.values,
                        title=f"Top 10 valeurs pour {col}",
                        color_discrete_sequence=['#00CC96']
                    )
                    visualizations[f"barchart_{col}"] = {
                        "type": "barchart",
                        "title": f"Top 10 valeurs pour {col}",
                        "html": fig.to_html(full_html=False)
                    }
            
            # Box plot pour les outliers
            if len(numeric_cols) > 0:
                fig = px.box(
                    self.data[numeric_cols[:3]], 
                    title="Box Plot - Détection d'Outliers"
                )
                visualizations["boxplot"] = {
                    "type": "boxplot",
                    "title": "Box Plot - Détection d'Outliers",
                    "html": fig.to_html(full_html=False)
                }
                
        except Exception as e:
            print(f"⚠️  Erreur lors de la génération des visualisations: {str(e)}")
        
        return visualizations
    
    def _generate_ai_insights(self) -> str:
        """Utilise Groq pour générer des insights sur les données"""
        if self.data is None:
            return "Aucune donnée disponible pour analyse"
        
        # Préparer un résumé des données pour l'IA
        data_summary = f"""
        Données analysées:
        - Fichier: {os.path.basename(self.file_path) if self.file_path else 'Inconnu'}
        - Nombre de lignes: {len(self.data)}
        - Nombre de colonnes: {len(self.data.columns)}
        - Colonnes: {list(self.data.columns)}
        - Types de données: {self.data.dtypes.astype(str).to_dict()}
        - Valeurs manquantes totales: {self.data.isnull().sum().sum()}
        - Pourcentage de valeurs manquantes: {(self.data.isnull().sum().sum() / (len(self.data) * len(self.data.columns))) * 100:.1f}%
        """
        
        prompt = f"""
        Tu es un expert en analyse de données. Analyse les données suivantes et fournis des insights business pertinents:
        
        {data_summary}
        
        Questions à considérer:
        1. Quelles tendances principales observes-tu dans les données?
        2. Y a-t-il des anomalies ou outliers potentiels à investiguer?
        3. Quelles relations entre variables semblent intéressantes pour l'analyse?
        4. Quelles recommandations d'action pourrais-tu faire basé sur ces données?
        5. Y a-t-il des problèmes de qualité de données évidents?
        
        Réponds de manière concise et structurée avec des points clés.
        """
        
        try:
            chat_completion = self.groq_client.chat.completions.create(
                messages=[{"role": "user", "content": prompt}],
                model="mixtral-8x7b-32768",
                temperature=0.7,
                max_tokens=600
            )
            return chat_completion.choices[0].message.content
        except Exception as e:
            return f"Erreur lors de la génération d'insights: {str(e)}"
    
    def _generate_recommendations(self) -> str:
        """Génère des recommandations pour l'amélioration des données"""
        recommendations = []
        
        # Vérifier les valeurs manquantes
        missing_cols = self.data.columns[self.data.isnull().any()].tolist()
        if missing_cols:
            recommendations.append(
                f"**Valeurs manquantes:** {len(missing_cols)} colonnes avec valeurs manquantes "
                f"({', '.join(missing_cols[:3])}{'...' if len(missing_cols) > 3 else ''}). "
                f"Considérez l'imputation ou le nettoyage."
            )
        
        # Vérifier les types de données
        for col in self.data.columns:
            if self.data[col].dtype == 'object':
                unique_count = self.data[col].nunique()
                if unique_count < 10 and unique_count > 1:
                    recommendations.append(
                        f"**Optimisation de type:** La colonne '{col}' pourrait être convertie en type catégoriel "
                        f"({unique_count} valeurs uniques)."
                    )
        
        # Vérifier les doublons
        duplicate_count = self.data.duplicated().sum()
        if duplicate_count > 0:
            recommendations.append(
                f"**Doublons:** {duplicate_count} lignes dupliquées détectées "
                f"({(duplicate_count/len(self.data))*100:.1f}%). Considérez leur suppression."
            )
        
        # Vérifier les colonnes constantes
        for col in self.data.columns:
            if self.data[col].nunique() == 1:
                recommendations.append(
                    f"**Colonne constante:** '{col}' n'a qu'une seule valeur. "
                    f"Considérez sa suppression si non informative."
                )
        
        return "\n\n".join(recommendations) if recommendations else "✅ Aucun problème majeur détecté. La qualité des données semble bonne."
    
    def _generate_data_quality_report(self) -> Dict[str, Any]:
        """Génère un rapport détaillé sur la qualité des données"""
        report = {
            "score": 0,
            "issues": [],
            "warnings": [],
            "successes": []
        }
        
        total_checks = 0
        passed_checks = 0
        
        # Check 1: Valeurs manquantes
        total_checks += 1
        missing_percentage = (self.data.isnull().sum().sum() / (len(self.data) * len(self.data.columns))) * 100
        if missing_percentage < 5:
            passed_checks += 1
            report["successes"].append(f"Faible taux de valeurs manquantes: {missing_percentage:.1f}%")
        elif missing_percentage < 20:
            report["warnings"].append(f"Taux modéré de valeurs manquantes: {missing_percentage:.1f}%")
        else:
            report["issues"].append(f"Taux élevé de valeurs manquantes: {missing_percentage:.1f}%")
        
        # Check 2: Doublons
        total_checks += 1
        duplicate_percentage = (self.data.duplicated().sum() / len(self.data)) * 100
        if duplicate_percentage < 1:
            passed_checks += 1
            report["successes"].append(f"Faible taux de doublons: {duplicate_percentage:.1f}%")
        elif duplicate_percentage < 5:
            report["warnings"].append(f"Taux modéré de doublons: {duplicate_percentage:.1f}%")
        else:
            report["issues"].append(f"Taux élevé de doublons: {duplicate_percentage:.1f}%")
        
        # Check 3: Colonnes avec un seul type
        total_checks += 1
        numeric_cols = len(self.data.select_dtypes(include=[np.number]).columns)
        categorical_cols = len(self.data.select_dtypes(include=['object']).columns)
        if numeric_cols > 0 and categorical_cols > 0:
            passed_checks += 1
            report["successes"].append("Mélange sain de types de données")
        else:
            report["warnings"].append("Données principalement d'un seul type")
        
        # Calcul du score
        report["score"] = int((passed_checks / total_checks) * 100) if total_checks > 0 else 0
        
        return report
    
    def handle_user_query(self, user_input: str) -> str:
        """
        Gère les requêtes utilisateur et route vers l'agent approprié
        
        Args:
            user_input: Message de l'utilisateur
            
        Returns:
            Réponse appropriée
        """
        # Liste de mots-clés pour le nettoyage de données
        cleaning_keywords = [
            "nettoyage", "clean", "data cleaning", "bonnes pratiques",
            "missing values", "valeurs manquantes", "outlier", "anomalie",
            "normalisation", "standardisation", "qualité des données",
            "doublon", "duplicate", "imputation", "formatage",
            "validation", "data quality", "prétraitement", "preprocessing"
        ]
        
        # Liste de mots-clés pour l'analyse des données
        analysis_keywords = [
            "analyse", "analysis", "statistique", "statistic",
            "tendance", "trend", "pattern", "corrélation",
            "distribution", "moyenne", "median", "écart type",
            "visualisation", "graphique", "chart", "plot"
        ]
        
        user_input_lower = user_input.lower()
        
        # Route vers l'agent Mistral pour le nettoyage
        if any(keyword in user_input_lower for keyword in cleaning_keywords):
            print("🔧 Routage vers l'agent Mistral (nettoyage de données)...")
            return self.mistral_agent.clean_data_best_practices(user_input)
        
        # Route vers Groq pour l'analyse générale
        elif any(keyword in user_input_lower for keyword in analysis_keywords):
            print("🤖 Routage vers Groq (analyse de données)...")
            return self._handle_analysis_query(user_input)
        
        # Route vers Mistral pour la conversation générale
        else:
            print("💬 Routage vers l'agent Mistral (conversation générale)...")
            return self.mistral_agent.start_conversation(user_input)
    
    def _handle_analysis_query(self, query: str) -> str:
        """Gère les requêtes d'analyse avec Groq"""
        if self.data is None:
            return "Veuillez d'abord charger un fichier Excel pour analyser les données."
        
        # Préparer le contexte
        context = f"""
        Données actuelles:
        - Nombre de lignes: {len(self.data)}
        - Nombre de colonnes: {len(self.data.columns)}
        - Colonnes: {list(self.data.columns)}
        - Types: {self.data.dtypes.astype(str).to_dict()}
        """
        
        prompt = f"""
        Contexte des données:
        {context}
        
        Question de l'utilisateur: {query}
        
        Réponds de manière précise et technique, en te basant sur les informations disponibles.
        Si la question nécessite des calculs spécifiques, explique comment les faire.
        """
        
        try:
            chat_completion = self.groq_client.chat.completions.create(
                messages=[{"role": "user", "content": prompt}],
                model="mixtral-8x7b-32768",
                temperature=0.7,
                max_tokens=500
            )
            return chat_completion.choices[0].message.content
        except Exception as e:
            return f"Erreur lors du traitement de la requête: {str(e)}"

class InteractiveDashboardApp:
    """Application interactive pour gérer le tableau de bord"""
    
    def __init__(self):
        self.agent = None
        
    def setup_agents(self):
        """Configure les agents avec les clés API"""
        print("\n" + "="*60)
        print("🔧 CONFIGURATION DES AGENTS IA")
        print("="*60)
        
        # Essayer d'abord les variables d'environnement
        groq_key = os.environ.get("GROQ_API_KEY")
        mistral_key = os.environ.get("MISTRAL_API_KEY")
        
        if not groq_key:
            groq_key = input("Entrez votre clé API Groq: ").strip()
        
        if not mistral_key:
            mistral_key = input("Entrez votre clé API Mistral: ").strip()
        
        mistral_agent_id = input("Entrez l'ID de votre agent Mistral personnalisé: ").strip()
        
        try:
            self.agent = DataDashboardAgent(groq_key, mistral_key, mistral_agent_id)
            print("\n✅ Agents configurés avec succès!")
            print(f"   • Groq: Connecté")
            print(f"   • Mistral: Connecté (Agent ID: {mistral_agent_id[:10]}...)")
            return True
        except Exception as e:
            print(f"\n❌ Erreur lors de la configuration: {str(e)}")
            return False
    
    def load_data_interactive(self):
        """Interface pour charger un fichier Excel"""
        print("\n" + "="*60)
        print("📁 CHARGEMENT DU FICHIER EXCEL")
        print("="*60)
        
        # Demander le chemin du fichier
        default_path = "data.xlsx" if os.path.exists("data.xlsx") else ""
        file_path = input(f"Chemin du fichier Excel [{default_path}]: ").strip()
        
        if not file_path and default_path:
            file_path = default_path
        elif not file_path:
            print("❌ Aucun fichier spécifié!")
            return False
        
        if not os.path.exists(file_path):
            print(f"❌ Fichier non trouvé: {file_path}")
            return False
        
        print(f"\n⏳ Chargement du fichier: {os.path.basename(file_path)}...")
        result = self.agent.load_excel_file(file_path)
        
        if result["success"]:
            data_info = result["data"]
            print(f"\n✅ Fichier chargé avec succès!")
            print(f"\n📊 Aperçu des données:")
            print(f"   • Fichier: {data_info['filename']}")
            print(f"   • Dimensions: {data_info['shape'][0]} lignes × {data_info['shape'][1]} colonnes")
            print(f"   • Colonnes: {', '.join(data_info['columns'][:5])}{'...' if len(data_info['columns']) > 5 else ''}")
            print(f"   • Types: {len(data_info['numeric_columns'])} numériques, {len(data_info['categorical_columns'])} catégorielles")
            print(f"   • Valeurs manquantes: {sum(data_info['missing_values'].values())}")
            
            # Afficher un aperçu
            if data_info['sample']:
                print(f"\n👁️  Aperçu (3 premières lignes):")
                df_preview = pd.DataFrame(data_info['sample'])
                print(df_preview.to_string(index=False))
            return True
        else:
            print(f"❌ Erreur: {result['error']}")
            return False
    
    def generate_dashboard_interactive(self):
        """Interface pour générer le tableau de bord"""
        if self.agent.data is None:
            print("❌ Veuillez d'abord charger un fichier Excel!")
            return
        
        print("\n" + "="*60)
        print("📈 GÉNÉRATION DU TABLEAU DE BORD")
        print("="*60)
        
        print("\n🎯 Options d'analyse:")
        print("   1. Analyse rapide (statistiques de base)")
        print("   2. Analyse complète (avec visualisations et insights IA)")
        print("   3. Analyse personnalisée (choix des visualisations)")
        
        choice = input("\n👉 Choisissez une option (1-3): ").strip()
        
        if choice == "1":
            analysis_type = "basic"
        elif choice == "2":
            analysis_type = "comprehensive"
        elif choice == "3":
            analysis_type = self._get_custom_analysis_options()
        else:
            print("⚠️  Option non reconnue, utilisation de l'analyse complète par défaut.")
            analysis_type = "comprehensive"
        
        print(f"\n{'⏳' if analysis_type == 'basic' else '🚀'} Génération du tableau de bord ({analysis_type})...")
        
        result = self.agent.generate_dashboard(analysis_type)
        
        if result["success"]:
            dashboard = result["dashboard"]
            
            # Afficher le résumé
            print("\n" + "="*60)
            print("📋 RÉSUMÉ DU TABLEAU DE BORD")
            print("="*60)
            
            # Informations de base
            stats = dashboard["summary_stats"]["basic_info"]
            print(f"\n📊 Informations de base:")
            print(f"   📄 Fichier: {os.path.basename(self.agent.file_path)}")
            print(f"   📈 Lignes: {stats['rows']:,}")
            print(f"   📉 Colonnes: {stats['columns']}")
            print(f"   💾 Mémoire: {stats['memory_usage']:.1f} MB")
            
            # Qualité des données
            missing = dashboard["summary_stats"]["missing_data"]
            duplicates = dashboard["summary_stats"]["duplicates"]
            print(f"\n⚠️  Qualité des données:")
            print(f"   ❌ Valeurs manquantes: {missing['total_missing']} ({missing['missing_percentage']:.1f}%)")
            print(f"   🔄 Doublons: {duplicates['count']} ({duplicates['percentage']:.1f}%)")
            
            # Score de qualité
            quality_report = dashboard["data_quality_report"]
            print(f"\n🏆 Score de qualité: {quality_report['score']}/100")
            
            if quality_report['issues']:
                print(f"\n🔴 Problèmes critiques:")
                for issue in quality_report['issues'][:3]:
                    print(f"   • {issue}")
            
            if quality_report['warnings']:
                print(f"\n🟡 Avertissements:")
                for warning in quality_report['warnings'][:3]:
                    print(f"   • {warning}")
            
            if quality_report['successes']:
                print(f"\n🟢 Points forts:")
                for success in quality_report['successes'][:3]:
                    print(f"   • {success}")
            
            # Insights IA
            print(f"\n🤖 Insights IA:")
            print("-" * 40)
            insights_lines = dashboard["insights"].split('\n')
            for line in insights_lines[:10]:  # Limiter à 10 lignes
                print(f"   {line}")
            if len(insights_lines) > 10:
                print(f"   ... ({len(insights_lines) - 10} lignes supplémentaires)")
            
            # Recommandations
            print(f"\n💡 Recommandations:")
            print("-" * 40)
            print(dashboard["recommendations"])
            
            # Visualisations
            viz_count = len(dashboard["visualizations"])
            if viz_count > 0:
                print(f"\n📈 Visualisations générées: {viz_count}")
                for viz_name, viz_info in dashboard["visualizations"].items():
                    print(f"   • {viz_info['title']}")
                
                # Demander la sauvegarde
                save_viz = input("\n💾 Sauvegarder les visualisations en HTML? (o/n): ").strip().lower()
                if save_viz in ['o', 'oui', 'y', 'yes']:
                    self.save_visualizations(dashboard["visualizations"])
            
            print("\n✅ Tableau de bord généré avec succès!")
            
        else:
            print(f"❌ Erreur: {result['error']}")
    
    def _get_custom_analysis_options(self) -> str:
        """Demande à l'utilisateur ses préférences d'analyse"""
        print("\n🎛️  Options personnalisées:")
        print("   Quels types d'analyse souhaitez-vous?")
        print("   1. Statistiques descriptives uniquement")
        print("   2. Visualisations uniquement")
        print("   3. Insights IA uniquement")
        print("   4. Tout inclus (complet)")
        
        choice = input("\n👉 Votre choix (1-4): ").strip()
        
        options_map = {
            "1": "statistics",
            "2": "visualizations",
            "3": "insights",
            "4": "comprehensive"
        }
        
        return options_map.get(choice, "comprehensive")
    
    def save_visualizations(self, visualizations: Dict[str, Any]):
        """Sauvegarde les visualisations en fichiers HTML"""
        save_dir = "dashboard_visualizations"
        os.makedirs(save_dir, exist_ok=True)
        
        timestamp = pd.Timestamp.now().strftime("%Y%m%d_%H%M%S")
        
        for name, viz_info in visualizations.items():
            try:
                # Créer un nom de fichier sécurisé
                safe_name = "".join(c for c in name if c.isalnum() or c in ('_', '-')).rstrip()
                file_path = os.path.join(save_dir, f"{timestamp}_{safe_name}.html")
                
                # Créer un fichier HTML complet
                html_content = f"""
                <!DOCTYPE html>
                <html>
                <head>
                    <title>{viz_info['title']}</title>
                    <script src="https://cdn.plot.ly/plotly-latest.min.js"></script>
                    <style>
                        body {{ font-family: Arial, sans-serif; margin: 40px; }}
                        .container {{ max-width: 1200px; margin: 0 auto; }}
                        .title {{ color: #333; border-bottom: 2px solid #636EFA; padding-bottom: 10px; }}
                        .timestamp {{ color: #666; font-size: 0.9em; }}
                        .plot-container {{ margin-top: 30px; border: 1px solid #ddd; padding: 20px; border-radius: 8px; }}
                    </style>
                </head>
                <body>
                    <div class="container">
                        <h1 class="title">{viz_info['title']}</h1>
                        <p class="timestamp">Généré le {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}</p>
                        <div class="plot-container">
                            {viz_info['html']}
                        </div>
                    </div>
                </body>
                </html>
                """
                
                with open(file_path, 'w', encoding='utf-8') as f:
                    f.write(html_content)
                
                print(f"   ✅ {file_path}")
                
            except Exception as e:
                print(f"   ❌ Erreur avec {name}: {str(e)}")
        
        print(f"\n📁 Toutes les visualisations ont été sauvegardées dans: {os.path.abspath(save_dir)}")
    
    def chat_interface(self):
        """Interface de chat avec les agents"""
        if not self.agent:
            print("❌ Veuillez d'abord configurer les agents!")
            return
        
        print("\n" + "="*60)
        print("💬 INTERFACE DE CHAT INTELLIGENTE")
        print("="*60)
        print("\n🤖 Je combine la puissance de Groq et Mistral pour vous aider!")
        print("\n💡 Exemples de questions:")
        print("   • 'Comment nettoyer les valeurs manquantes?' → Agent Mistral")
        print("   • 'Analyse la distribution des données' → Agent Groq")
        print("   • 'Génère un rapport sur la qualité' → Agent Groq")
        print("   • 'Quelles sont les bonnes pratiques de prétraitement?' → Agent Mistral")
        print("\n📝 Tapez 'menu' pour revenir au menu principal.")
        print("📝 Tapez 'dashboard' pour regénérer le tableau de bord.")
        print("📝 Tapez 'exit' ou 'quit' pour quitter.")
        
        while True:
            try:
                user_input = input("\n👤 Vous: ").strip()
                
                if not user_input:
                    continue
                
                if user_input.lower() in ['menu', 'm']:
                    print("↩️  Retour au menu principal...")
                    break
                elif user_input.lower() in ['exit', 'quit', 'q']:
                    print("\n👋 Au revoir!")
                    sys.exit(0)
                elif user_input.lower() == 'dashboard':
                    self.generate_dashboard_interactive()
                    continue
                
                # Traiter la requête
                print("\n🤖 Agent: ", end="", flush=True)
                response = self.agent.handle_user_query(user_input)
                
                # Afficher la réponse de manière élégante
                lines = response.split('\n')
                for i, line in enumerate(lines):
                    if i == 0:
                        print(line)
                    else:
                        print(f"      {line}" if line.strip() else "")
                        
            except KeyboardInterrupt:
                print("\n\n⚠️  Interruption détectée. Retour au menu...")
                break
            except Exception as e:
                print(f"\n❌ Erreur: {str(e)}")
    
    def display_welcome(self):
        """Affiche le message de bienvenue"""
        print("\n" + "="*60)
        print("🚀 AGENT DE TABLEAU DE BORD INTELLIGENT")
        print("="*60)
        print("\n🌟 Fonctionnalités principales:")
        print("   • 📊 Analyse avancée de fichiers Excel")
        print("   • 🤖 Double agent IA (Groq + Mistral)")
        print("   • 📈 Génération automatique de visualisations")
        print("   • 🔧 Conseil en nettoyage de données")
        print("   • 💬 Interface conversationnelle intelligente")
    
    def run(self):
        """Exécute l'application interactive"""
        self.display_welcome()
        
        # Configuration initiale
        if not self.setup_agents():
            print("❌ Échec de la configuration. Vérifiez vos clés API.")
            return
        
        while True:
            print("\n" + "="*60)
            print("🏠 MENU PRINCIPAL")
            print("="*60)
            print("\n📋 Options disponibles:")
            print("   1. 📁 Charger un nouveau fichier Excel")
            print("   2. 📊 Générer/Afficher le tableau de bord")
            print("   3. 💬 Chat avec les agents IA")
            print("   4. 🔧 Reconfigurer les agents")
            print("   5. 📤 Exporter les résultats")
            print("   6. 🚪 Quitter l'application")
            
            try:
                choice = input("\n👉 Votre choix (1-6): ").strip()
                
                if choice == "1":
                    self.load_data_interactive()
                elif choice == "2":
                    if self.agent and self.agent.data is not None:
                        self.generate_dashboard_interactive()
                    else:
                        print("❌ Veuillez d'abord charger un fichier Excel!")
                elif choice == "3":
                    self.chat_interface()
                elif choice == "4":
                    self.setup_agents()
                elif choice == "5":
                    self.export_results()
                elif choice == "6":
                    print("\n👋 Merci d'avoir utilisé l'agent de tableau de bord!")
                    break
                else:
                    print("❌ Option invalide. Veuillez choisir entre 1 et 6.")
                    
            except KeyboardInterrupt:
                print("\n\n⚠️  Interruption détectée. Quitter? (o/n): ", end="")
                if input().strip().lower() in ['o', 'oui', 'y', 'yes']:
                    print("👋 Au revoir!")
                    break
    
    def export_results(self):
        """Exporte les résultats dans différents formats"""
        if not self.agent or not self.agent.data:
            print("❌ Aucune donnée à exporter!")
            return
        
        print("\n" + "="*60)
        print("📤 EXPORTATION DES RÉSULTATS")
        print("="*60)
        
        print("\n📁 Formats disponibles:")
        print("   1. 📊 Excel (données + rapport)")
        print("   2. 📄 HTML (tableau de bord complet)")
        print("   3. 📝 CSV (données nettoyées)")
        print("   4. 📋 JSON (métadonnées)")
        
        try:
            choice = input("\n👉 Format d'export (1-4): ").strip()
            
            timestamp = pd.Timestamp.now().strftime("%Y%m%d_%H%M%S")
            base_name = os.path.splitext(os.path.basename(self.agent.file_path))[0] if self.agent.file_path else "dashboard"
            
            if choice == "1":
                # Export Excel
                output_file = f"export_{base_name}_{timestamp}.xlsx"
                with pd.ExcelWriter(output_file, engine='openpyxl') as writer:
                    self.agent.data.to_excel(writer, sheet_name='Données', index=False)
                    
                    # Ajouter un rapport
                    report_df = pd.DataFrame({
                        'Métrique': ['Lignes', 'Colonnes', 'Valeurs manquantes', 'Doublons'],
                        'Valeur': [
                            len(self.agent.data),
                            len(self.agent.data.columns),
                            self.agent.data.isnull().sum().sum(),
                            self.agent.data.duplicated().sum()
                        ]
                    })
                    report_df.to_excel(writer, sheet_name='Rapport', index=False)
                
                print(f"✅ Données exportées vers: {output_file}")
                
            elif choice == "2":
                # Export HTML
                output_file = f"dashboard_{base_name}_{timestamp}.html"
                self._export_html_dashboard(output_file)
                print(f"✅ Tableau de bord exporté vers: {output_file}")
                
            elif choice == "3":
                # Export CSV
                output_file = f"donnees_{base_name}_{timestamp}.csv"
                self.agent.data.to_csv(output_file, index=False, encoding='utf-8-sig')
                print(f"✅ Données exportées vers: {output_file}")
                
            elif choice == "4":
                # Export JSON
                output_file = f"metadata_{base_name}_{timestamp}.json"
                metadata = {
                    "file": self.agent.file_path,
                    "shape": self.agent.data.shape,
                    "columns": list(self.agent.data.columns),
                    "dtypes": self.agent.data.dtypes.astype(str).to_dict(),
                    "summary_stats": self.agent._generate_summary_statistics()
                }
                with open(output_file, 'w', encoding='utf-8') as f:
                    json.dump(metadata, f, indent=2, ensure_ascii=False)
                print(f"✅ Métadonnées exportées vers: {output_file}")
                
            else:
                print("❌ Format non reconnu.")
                
        except Exception as e:
            print(f"❌ Erreur lors de l'exportation: {str(e)}")
    
    def _export_html_dashboard(self, output_file: str):
        """Exporte le tableau de bord complet en HTML"""
        html_content = """
        <!DOCTYPE html>
        <html>
        <head>
            <title>Tableau de Bord - Analyse de Données</title>
            <script src="https://cdn.plot.ly/plotly-latest.min.js"></script>
            <style>
                body { font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif; 
                       margin: 0; padding: 20px; background-color: #f5f5f5; }
                .container { max-width: 1400px; margin: 0 auto; background: white; 
                           padding: 30px; border-radius: 10px; box-shadow: 0 2px 10px rgba(0,0,0,0.1); }
                .header { text-align: center; padding-bottom: 20px; border-bottom: 3px solid #4a6fa5; }
                .section { margin: 30px 0; padding: 20px; border: 1px solid #ddd; border-radius: 8px; }
                .section-title { color: #4a6fa5; border-bottom: 2px solid #eee; padding-bottom: 10px; }
                .grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(500px, 1fr)); gap: 20px; }
                .plot-container { background: white; padding: 15px; border-radius: 5px; border: 1px solid #eee; }
                .metric-card { background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); 
                             color: white; padding: 20px; border-radius: 8px; margin: 10px; }
                .metrics-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(200px, 1fr)); gap: 15px; }
            </style>
        </head>
        <body>
            <div class="container">
                <div class="header">
                    <h1>📊 Tableau de Bord Analytique</h1>
                    <p>Généré automatiquement par l'Agent IA</p>
                    <p>Fichier: """ + (os.path.basename(self.agent.file_path) if self.agent.file_path else "Non spécifié") + """</p>
                    <p>Date: """ + pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S') + """</p>
                </div>
        """
        
        # Ajouter les visualisations
        if self.agent.dashboard_config['visualizations']:
            html_content += """
                <div class="section">
                    <h2 class="section-title">📈 Visualisations</h2>
                    <div class="grid">
            """
            
            for viz_name, viz_info in self.agent.dashboard_config['visualizations'].items():
                html_content += f"""
                        <div class="plot-container">
                            <h3>{viz_info['title']}</h3>
                            {viz_info['html']}
                        </div>
                """
            
            html_content += """
                    </div>
                </div>
            """
        
        # Ajouter les insights
        if self.agent.dashboard_config['insights']:
            html_content += f"""
                <div class="section">
                    <h2 class="section-title">🤖 Insights IA</h2>
                    <div style="background: #f8f9fa; padding: 15px; border-radius: 5px;">
                        {self.agent.dashboard_config['insights'].replace('\n', '<br>')}
                    </div>
                </div>
            """
        
        # Ajouter les recommandations
        if self.agent.dashboard_config['recommendations']:
            html_content += f"""
                <div class="section">
                    <h2 class="section-title">💡 Recommandations</h2>
                    <div style="background: #fff3cd; padding: 15px; border-radius: 5px; border-left: 4px solid #ffc107;">
                        {self.agent.dashboard_config['recommendations'].replace('\n', '<br>')}
                    </div>
                </div>
            """
        
        html_content += """
            </div>
        </body>
        </html>
        """
        
        with open(output_file, 'w', encoding='utf-8') as f:
            f.write(html_content)

def main():
    """Fonction principale"""
    print("\n🔧 Préparation de l'environnement...")
    
    # Vérifier les dépendances
    try:
        import pandas as pd
        import plotly
        from groq import Groq
        from mistralai import Mistral
    except ImportError as e:
        print(f"\n❌ Dépendance manquante: {e}")
        print("\n📦 Installation requise:")
        print("pip install pandas plotly openpyxl groq mistralai requests numpy")
        return
    
    # Créer et exécuter l'application
    app = InteractiveDashboardApp()
    app.run()

if __name__ == "__main__":
    main()