"""
Movie Recommendation System Views
Integrates with advanced TMDB model training system
Comentado en español por: Yaneidy Masiel Williams Vásquez
Asignatura: introduccion a la inteligencia artificial/ ITLA
Archivo: recommender/Views.py
descripción: Aquí se encuentra la clase principal de recomendacion basada en IA y las vistas de 
Django que controlan la interfaz web y las APIs.
"""
import logging
import os
import threading
from pathlib import Path
from typing import Dict, List, Optional
from difflib import get_close_matches

import pandas as pd
import numpy as np
from scipy.sparse import load_npz
import json
from django.conf import settings
from django.http import JsonResponse
from django.shortcuts import render
from django.views.decorators.http import require_http_methods

logger = logging.getLogger(__name__)

# Global cache for recommender system
_RECOMMENDER = None
_MODEL_LOADING = False
_MODEL_LOAD_PROGRESS = 0
_LOADING_THREAD = None
_LOAD_ERROR = None


class MovieRecommender:
    """Esta parte se encarga de gestionar el motor de inteligenciar artificial.
    Su objetivo es cargar a la memoria RAM del servidor los archivos optimizados
    para buscra y recomendar las peliculas de forma rapida. Si no se carga 
    todo a la RAM entonces la pagina seria muy lenta"""
    
    def __init__(self, model_dir='models', progress_callback=None):
        """Define el directorio donde se ecuentran los modelos de IA. tambien el programa
        arranca indicando la carpeta exacta donde estan guardados los archivos que debe 
        recomendar"""
        self.model_dir = Path(model_dir)
        self.metadata = None
        self.similarity_matrix = None
        self.title_to_idx = None
        self.config = None
        self._load_models(progress_callback)
    
    def _load_models(self, progress_callback=None):
        """carga los archivos matematicos y de metadatos necesarios para el filtrado
        basado en el contenido. este utiliza formatos como apache parquet y matrices 
        comprimidas NPZ."""
        global _MODEL_LOAD_PROGRESS
        logger.info(f"Loading models from {self.model_dir}...")
        
        # Aqui se cargan los metadatos de las peliculas (titulos,genero,calificaciones etc)
        
        if progress_callback:
            progress_callback(10)
        self.metadata = pd.read_parquet(self.model_dir / 'movie_metadata.parquet')
        if progress_callback:
            progress_callback(25)
        
        # Carga el diccionario de indices que mapea titulos de peliculas e identificadores numericos 
        if progress_callback:
            progress_callback(40)
        if (self.model_dir / 'similarity_matrix.npz').exists():
            self.similarity_matrix = load_npz(self.model_dir / 'similarity_matrix.npz').toarray()
        else:
            self.similarity_matrix = np.load(self.model_dir / 'similarity_matrix.npy')
        if progress_callback:
            progress_callback(65)
        
        # Carga la matriz de similitud de coseno calculada mediante aprendizaje automatico, esto analiza que tan parecidas son unas peliculas con otras.
        with open(self.model_dir / 'title_to_idx.json', 'r') as f:
            self.title_to_idx = json.load(f)
        if progress_callback:
            progress_callback(80)
        
        # verifica que todos los componentes clave se hayan cargado con exito
        with open(self.model_dir / 'config.json', 'r') as f:
            self.config = json.load(f)
        if progress_callback:
            progress_callback(100)
        
        logger.info(f"Loaded {self.config['n_movies']:,} movies successfully")
    
    def find_movie(self, title: str) -> Optional[str]:
        """esta funcion se encarga de rescatar al usuario si se equivoca al hacer su busqueda.
        aunque cometa errores de escritura la pagina arrojara los tirulos mas parecidos 
        a lo que el usuario esta buscando"""
        matches = get_close_matches(title, self.title_to_idx.keys(), n=1, cutoff=0.6)
        return matches[0] if matches else None
    
    def search_movies(self, query: str, n: int = 20) -> List[str]:
        """esta funcion es para busqueda parcial, o autocompletado. si el usuario escribe una palabra
        pues le va a sugerir peliculas que contengan esta palabra luego filtrar todo el contenido."""
        query_lower = query.lower()
        return [title for title in self.title_to_idx.keys() 
                if query_lower in title.lower()][:n]
    
    def get_recommendations(
        self,
        movie_title: str,
        n: int = 15,
        min_rating: float = None
    ) -> Dict:
        """Genera recomendaciones de películas utilizando un sistema de recomendación basado en contenido.

        El algoritmo compara la película seleccionada con todas las demás 
        mediante la métrica de similitud del coseno (Cosine Similarity), calcula el grado de semejanza entre ellas y devuelve las 'n' películas más similares.
          Además, permite aplicar filtros opcionales, como una calificación mínima, antes de generar las recomendaciones."""
        matched_title = self.find_movie(movie_title)
        if not matched_title:
            return {'error': f"Movie '{movie_title}' not found", 'suggestions': self.search_movies(movie_title, 5)}
        
        movie_idx = self.title_to_idx[matched_title]
        source_movie = self.metadata.iloc[movie_idx]
        
        # Obtiene los puntajes de similitud de la película seleccionada desde la matriz de similitud, los ordena de mayor 
        # a menor, excluye la película de referencia y recorre las más similares para generar la lista de recomendaciones hasta 
        # alcanzar la cantidad para el que la pagina esta diseñada.
        sim_scores = list(enumerate(self.similarity_matrix[movie_idx]))
        sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)[1:]  # Exclude self
        
        recommendations = []
        for idx, score in sim_scores:
            if len(recommendations) >= n:
                break
            
            movie = self.metadata.iloc[idx]
            
            # Rating filter
            if min_rating and movie['vote_average'] < min_rating:
                continue
            
            recommendations.append({
                'title': movie['title'],
                'release_date': movie['release_date'] if pd.notna(movie['release_date']) else 'Unknown',
                'production': movie['primary_company'] if pd.notna(movie['primary_company']) else 'Unknown',
                'genres': ', '.join(movie['genres'][:3]) if isinstance(movie['genres'], list) else 'N/A',
                'rating': f"{movie['vote_average']:.1f}/10" if pd.notna(movie['vote_average']) else 'N/A',
                'votes': f"{movie['vote_count']:,}" if pd.notna(movie['vote_count']) else 'N/A',
                'similarity_score': f"{score:.3f}",
                'imdb_id': movie['imdb_id'] if pd.notna(movie['imdb_id']) else None,
                'poster_url': f"https://image.tmdb.org/t/p/w500{movie['poster_path']}" if pd.notna(movie['poster_path']) else None,
                'google_link': f"https://www.google.com/search?q={'+'.join(movie['title'].split())}+movie",
                'imdb_link': f"https://www.imdb.com/title/{movie['imdb_id']}" if pd.notna(movie['imdb_id']) else None
            })
        
        return {
            'query_movie': matched_title,
            'source_movie': {
                'production': source_movie['primary_company'] if pd.notna(source_movie['primary_company']) else 'Unknown',
                'rating': f"{source_movie['vote_average']:.1f}/10" if pd.notna(source_movie['vote_average']) else 'N/A',
                'genres': ', '.join(source_movie['genres'][:3]) if isinstance(source_movie['genres'], list) else 'N/A'
            },
            'recommendations': recommendations
        }


def _load_model_in_background():
    """esta funcion es responsable de inicializar el motor de recomendaciones sin bloquear el 
    fundionamiento de Django. Para ello, localiza los archivos del modelo
    previamente entrenado (TF-IDF, reducción de dimensionalidad mediante
    SVD, matriz de similitud y metadatos), crea una instancia de
    MovieRecommender y mantiene actualizado el estado del proceso de carga.
      
      Además, registra el progreso de la inicialización y almacena cualquier
    error que pueda producirse, permitiendo que el resto de la aplicación
    conozca si el sistema de recomendación está listo para atender
    solicitudes. """
    global _RECOMMENDER, _MODEL_LOADING, _MODEL_LOAD_PROGRESS, _LOAD_ERROR
    
    _MODEL_LOADING = True
    _MODEL_LOAD_PROGRESS = 0
    _LOAD_ERROR = None
    
    # # Obtiene la ruta donde se encuentran almacenados los archivos del
    # modelo entrenado. La ubicación puede definirse en la configuración
    # de Django (settings), mediante una variable de entorno o, en caso
    # contrario, utilizar el directorio "models" por defecto.
    model_dir = getattr(settings, 'MODEL_DIR', os.environ.get('MODEL_DIR', 'models'))
    
    # Si el directorio especificado no existe, utiliza la carpeta "static"
    # como ubicación alternativa para localizar los archivos del modelo.
    if not Path(model_dir).exists():
        model_dir = 'static'
        logger.warning(f"Model directory not found, using static directory")
    
    try:
        def progress_callback(progress):
            global _MODEL_LOAD_PROGRESS
            _MODEL_LOAD_PROGRESS = progress
            logger.info(f"Model loading progress: {progress}%")
        
        _RECOMMENDER = MovieRecommender(model_dir, progress_callback)
        _MODEL_LOADING = False
        _MODEL_LOAD_PROGRESS = 100
        logger.info("Model loaded successfully")
    except Exception as e:
        # Si ocurre un error durante la inicialización, se actualiza el
        # estado del sistema y se almacena el mensaje de error para que
        # pueda ser consultado por la aplicación o registrado en los logs.
        _MODEL_LOADING = False
        _LOAD_ERROR = str(e)
        logger.error(f"Failed to load recommender: {e}")


def _start_model_loading():
    """Inicia la carga del modelo de recomendación en un hilo de ejecución
    independiente, siempre que este no se encuentre cargado o en proceso
    de inicialización.

    Esta función evita que se creen múltiples hilos de carga simultáneamente,
    garantizando que el modelo sea inicializado una única vez durante la
    ejecución de la aplicación. De esta manera, el servidor puede continuar
    atendiendo solicitudes mientras el sistema de recomendación prepara los
    recursos necesarios."""
    global _LOADING_THREAD, _RECOMMENDER, _MODEL_LOADING
    
    if _RECOMMENDER is None and not _MODEL_LOADING:
        if _LOADING_THREAD is None or not _LOADING_THREAD.is_alive():
            logger.info("Starting model loading in background...")
            _LOADING_THREAD = threading.Thread(target=_load_model_in_background, daemon=True)
            _LOADING_THREAD.start()


def _get_recommender():
    """Obtiene la instancia única (Singleton) del motor de recomendación.

    Si el modelo aún no ha sido inicializado, inicia el proceso de carga
    en segundo plano y devuelve None hasta que la inicialización finalice.
    En caso de producirse un error durante la carga, la excepción se
    propaga para que pueda ser gestionada por las vistas de la aplicación.

    Returns:
        MovieRecommender: Instancia del motor de recomendación cuando
        está disponible."""
    global _RECOMMENDER, _LOAD_ERROR

     # Si el modelo aún no está disponible, inicia su carga.
    if _RECOMMENDER is None:
        _start_model_loading()

         # Si ocurrió un error durante la inicialización,
        # se informa a la aplicación.
        if _LOAD_ERROR:
            raise Exception(_LOAD_ERROR)
        return None
    
    return _RECOMMENDER


@require_http_methods(["GET", "POST"])
def main(request):
    """
     Vista principal del sistema de recomendación de películas.

    Gestiona la interacción entre el usuario y el motor de recomendación.

    Flujo de funcionamiento:
        - Solicitudes GET:
            Muestra la página principal con el listado de películas
            disponibles para realizar búsquedas.

        - Solicitudes POST:
            Recibe el nombre de una película introducido por el usuario,
            consulta el modelo de recomendación y muestra las películas
            más similares utilizando el algoritmo basado en contenido.

    Si el modelo aún se encuentra cargándose, la vista informa al usuario
    sobre el estado del sistema y evita ejecutar recomendaciones hasta
    que la inicialización haya finalizado.
    """
    # Start loading model if not already loading/loaded
    _start_model_loading()
    
    recommender = _get_recommender()
    
    # If model is still loading, show the page with loading state
    if recommender is None:
        if request.method == 'GET':
            return render(request, 'recommender/index.html', {
                'all_movie_names': [],
                'total_movies': 0,
            })
        else:
            # For POST requests, return error if model not ready
            return render(request, 'recommender/index.html', {
                'all_movie_names': [],
                'total_movies': 0,
                'error_message': 'Model is still loading. Please wait a moment and try again.',
            })
    
    # Model is loaded, proceed normally
    titles_list = list(recommender.title_to_idx.keys())
    
    if request.method == 'GET':
        return render(
            request,
            'recommender/index.html',
            {
                'all_movie_names': titles_list,
                'total_movies': len(titles_list),
            }
        )
    
    # POST request - process search
    movie_name = request.POST.get('movie_name', '').strip()
    
    if not movie_name:
        return render(
            request,
            'recommender/index.html',
            {
                'all_movie_names': titles_list,
                'total_movies': len(titles_list),
                'error_message': 'Please enter a movie name.',
            }
        )
    
    # Get recommendations
    result = recommender.get_recommendations(movie_name, n=15)
    
    if 'error' in result:
        return render(
            request,
            'recommender/index.html',
            {
                'all_movie_names': titles_list,
                'total_movies': len(titles_list),
                'input_movie_name': movie_name,
                'error_message': result['error'],
                'suggestions': result.get('suggestions', [])
            }
        )
    
    return render(
        request,
        'recommender/result.html',
        {
            'all_movie_names': titles_list,
            'input_movie_name': result['query_movie'],
            'source_movie': result['source_movie'],
            'recommended_movies': result['recommendations'],
            'total_recommendations': len(result['recommendations']),
        }
    )


@require_http_methods(["GET"])
def search_movies(request):
    """ Servicio REST utilizado por el autocompletado del buscador.

    Recibe una cadena de texto parcial introducida por el usuario y
    devuelve un conjunto de títulos que coinciden con la búsqueda.
    Esta funcionalidad mejora la experiencia del usuario al facilitar
    la selección de películas existentes en el conjunto de datos."""
    query = request.GET.get('q', '').strip()
    
    if len(query) < 2:
        return JsonResponse({'movies': [], 'count': 0})
    
    try:
        recommender = _get_recommender()
        
        if recommender is None:
            return JsonResponse({'movies': [], 'count': 0, 'loading': True})
        
        matching_movies = recommender.search_movies(query, n=20)
        
        return JsonResponse({
            'movies': matching_movies,
            'count': len(matching_movies)
        })
        
    except Exception as e:
        logger.error(f"Error in search: {e}")
        return JsonResponse({'error': 'Search failed'}, status=500)


@require_http_methods(["GET"])
def model_status(request):
    """API endpoint to check model loading status"""
    global _RECOMMENDER, _MODEL_LOADING, _MODEL_LOAD_PROGRESS, _LOAD_ERROR
    
    # Start loading if not already started
    _start_model_loading()
    
    if _LOAD_ERROR:
        return JsonResponse({
            'loaded': False,
            'progress': 0,
            'status': 'error',
            'error': _LOAD_ERROR
        })
    elif _RECOMMENDER is not None:
        return JsonResponse({
            'loaded': True,
            'progress': 100,
            'status': 'ready'
        })
    elif _MODEL_LOADING:
        return JsonResponse({
            'loaded': False,
            'progress': _MODEL_LOAD_PROGRESS,
            'status': 'loading'
        })
    else:
        return JsonResponse({
            'loaded': False,
            'progress': 0,
            'status': 'initializing'
        })


@require_http_methods(["GET"])
def health_check(request):
    """Permite verificar si los modelos de aprendizaje automatico 
    cargaron correctamente y el estado general de la app.
        Además, proporciona información básica sobre el modelo cargado,
    como la cantidad de películas disponibles y la ubicación de los
    archivos utilizados.
"""
    try:
        recommender = _get_recommender()
        return JsonResponse({
            'status': 'healthy',
            'movies_loaded': recommender.config['n_movies'],
            'model_dir': str(recommender.model_dir),
            'model_loaded': True
        })
    except Exception as e:
        logger.error(f"Health check failed: {e}")
        return JsonResponse({
            'status': 'unhealthy',
            'error': str(e)
        }, status=503)
