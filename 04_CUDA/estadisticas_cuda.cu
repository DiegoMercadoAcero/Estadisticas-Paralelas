%%writefile estadisticas_cuda.cu
#include <iostream>
#include <vector>
#include <cmath>
#include <cstdio>
#include <iomanip>
#include <string>
#include <climits>
#include <cuda_runtime.h>

using namespace std;

#define BLOCK_SIZE 256
#define RANGO_MAX 1000001

// Macro para verificar errores de CUDA
#define CUDA_CHECK(call) \
    do { \
        cudaError_t err = call; \
        if (err != cudaSuccess) { \
            cerr << "Error CUDA en " << __FILE__ << ":" << __LINE__ << " -> " \
                 << cudaGetErrorString(err) << endl; \
            exit(EXIT_FAILURE); \
        } \
    } while (0)

// Kernel 1: Suma, Min, Max, Inversos, Logaritmos y Conteo de Ceros usando Memoria Compartida
__global__ void kernel_estadisticas_basicas(
    const int* __restrict__ d_datos,
    size_t N,
    double* d_suma,
    int* d_min,
    int* d_max,
    double* d_suma_inv,
    double* d_suma_log,
    int* d_ceros
) {
    __shared__ double s_suma[BLOCK_SIZE];
    __shared__ int s_min[BLOCK_SIZE];
    __shared__ int s_max[BLOCK_SIZE];
    __shared__ double s_inv[BLOCK_SIZE];
    __shared__ double s_log[BLOCK_SIZE];
    __shared__ int s_ceros[BLOCK_SIZE];

    int tid = threadIdx.x;
    size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = blockDim.x * gridDim.x;

    double local_suma = 0.0;
    int local_min = INT_MAX;
    int local_max = INT_MIN;
    double local_inv = 0.0;
    double local_log = 0.0;
    int local_ceros = 0;

    // Grid-stride loop para procesar todos los elementos
    for (size_t i = idx; i < N; i += stride) {
        int x = d_datos[i];
        local_suma += static_cast<double>(x);
        if (x < local_min) local_min = x;
        if (x > local_max) local_max = x;

        if (x == 0) {
            local_ceros++;
        } else {
            double dx = static_cast<double>(x);
            local_inv += 1.0 / dx;
            local_log += log(dx);
        }
    }

    s_suma[tid] = local_suma;
    s_min[tid] = local_min;
    s_max[tid] = local_max;
    s_inv[tid] = local_inv;
    s_log[tid] = local_log;
    s_ceros[tid] = local_ceros;
    __syncthreads();

    // Reduccion en arbol dentro de la memoria compartida del bloque
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            s_suma[tid] += s_suma[tid + s];
            if (s_min[tid + s] < s_min[tid]) s_min[tid] = s_min[tid + s];
            if (s_max[tid + s] > s_max[tid]) s_max[tid] = s_max[tid + s];
            s_inv[tid] += s_inv[tid + s];
            s_log[tid] += s_log[tid + s];
            s_ceros[tid] += s_ceros[tid + s];
        }
        __syncthreads();
    }

    // El hilo 0 de cada bloque acumula en memoria global
    if (tid == 0) {
        atomicAdd(d_suma, s_suma[0]);
        atomicMin(d_min, s_min[0]);
        atomicMax(d_max, s_max[0]);
        atomicAdd(d_suma_inv, s_inv[0]);
        atomicAdd(d_suma_log, s_log[0]);
        atomicAdd(d_ceros, s_ceros[0]);
    }
}

// Kernel 2: Suma de diferencias al cuadrado para Varianza
__global__ void kernel_varianza(
    const int* __restrict__ d_datos,
    size_t N,
    double media,
    double* d_suma_diff_cuad
) {
    __shared__ double s_diff[BLOCK_SIZE];

    int tid = threadIdx.x;
    size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = blockDim.x * gridDim.x;

    double local_diff_cuad = 0.0;
    for (size_t i = idx; i < N; i += stride) {
        double diff = static_cast<double>(d_datos[i]) - media;
        local_diff_cuad += diff * diff;
    }

    s_diff[tid] = local_diff_cuad;
    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            s_diff[tid] += s_diff[tid + s];
        }
        __syncthreads();
    }

    if (tid == 0) {
        atomicAdd(d_suma_diff_cuad, s_diff[0]);
    }
}

// Kernel 3: Histograma paralelo en GPU para Mediana y Moda(s)
__global__ void kernel_histograma(
    const int* __restrict__ d_datos,
    size_t N,
    int* d_histograma
) {
    size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = blockDim.x * gridDim.x;

    for (size_t i = idx; i < N; i += stride) {
        atomicAdd(&d_histograma[d_datos[i]], 1);
    }
}

int main() {
    // Mostrar informacion de la GPU utilizada (evidencia para el video)
    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    cout << "---------------- CARACTERISTICAS DE LA GPU -----------------" << endl;
    cout << "Dispositivo GPU:        " << prop.name << endl;
    cout << "Multiprocesadores (SM): " << prop.multiProcessorCount << endl;
    cout << fixed << setprecision(2);
    cout << "Memoria Global GPU:     " << (prop.totalGlobalMem / (1024.0 * 1024.0 * 1024.0)) << " GB" << endl;
    cout << "------------------------------------------------------------" << endl;

    // 1. Lectura del archivo desde disco (fuera del tiempo de procesamiento)
    const string ruta_archivo = "datos.txt";
    vector<int> h_datos;
    h_datos.reserve(10000100);

    FILE* archivo = fopen(ruta_archivo.c_str(), "r");
    if (!archivo) {
        cerr << "Error: No se pudo abrir 'datos.txt'. Asegurate de subirlo al entorno de Colab." << endl;
        return 1;
    }

    cout << "Leyendo archivo " << ruta_archivo << " ..." << endl;
    char* buffer = new char[8 * 1024 * 1024];
    setvbuf(archivo, buffer, _IOFBF, 8 * 1024 * 1024);

    int valor;
    while (fscanf(archivo, "%d", &valor) == 1) {
        h_datos.push_back(valor);
    }

    fclose(archivo);
    delete[] buffer;

    size_t N = h_datos.size();
    if (N == 0) {
        cerr << "El archivo esta vacio." << endl;
        return 1;
    }
    cout << "Lectura completada. Total de elementos: " << N << endl;
    cout << "Iniciando procesamiento paralelo en GPU (CUDA)..." << endl;

    // Reserva de memoria en Device (GPU) antes de cronometrar
    int* d_datos = nullptr;
    double* d_suma = nullptr;
    int* d_min = nullptr;
    int* d_max = nullptr;
    double* d_suma_inv = nullptr;
    double* d_suma_log = nullptr;
    int* d_ceros = nullptr;
    double* d_suma_diff_cuad = nullptr;
    int* d_histograma = nullptr;

    CUDA_CHECK(cudaMalloc(&d_datos, N * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_suma, sizeof(double)));
    CUDA_CHECK(cudaMalloc(&d_min, sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_max, sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_suma_inv, sizeof(double)));
    CUDA_CHECK(cudaMalloc(&d_suma_log, sizeof(double)));
    CUDA_CHECK(cudaMalloc(&d_ceros, sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_suma_diff_cuad, sizeof(double)));
    CUDA_CHECK(cudaMalloc(&d_histograma, RANGO_MAX * sizeof(int)));

    // Eventos CUDA para medicion precisa de tiempo en GPU
    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));

    // =========================================================================
    // INICIO DE MEDICION DE TIEMPO (SOLO PROCESAMIENTO EN GPU)
    // =========================================================================
    CUDA_CHECK(cudaEventRecord(start));

    // Inicializar acumuladores en GPU
    double init_zero_d = 0.0;
    int init_zero_i = 0;
    int init_min = INT_MAX;
    int init_max = INT_MIN;

    CUDA_CHECK(cudaMemcpy(d_datos, h_datos.data(), N * sizeof(int), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_suma, &init_zero_d, sizeof(double), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_min, &init_min, sizeof(int), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_max, &init_max, sizeof(int), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_suma_inv, &init_zero_d, sizeof(double), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_suma_log, &init_zero_d, sizeof(double), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_ceros, &init_zero_i, sizeof(int), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_suma_diff_cuad, &init_zero_d, sizeof(double), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(d_histograma, 0, RANGO_MAX * sizeof(int)));

    // Configuracion de malla (Grid) y bloques
    int numBlocks = (N + BLOCK_SIZE - 1) / BLOCK_SIZE;
    if (numBlocks > 4096) numBlocks = 4096;

    // 1. Ejecutar Kernel 1 (Suma, Min, Max, Inversos, Logaritmos, Ceros)
    kernel_estadisticas_basicas<<<numBlocks, BLOCK_SIZE>>>(
        d_datos, N, d_suma, d_min, d_max, d_suma_inv, d_suma_log, d_ceros
    );
    CUDA_CHECK(cudaGetLastError());

    // Recuperar suma para calcular la media
    double h_suma = 0.0;
    CUDA_CHECK(cudaMemcpy(&h_suma, d_suma, sizeof(double), cudaMemcpyDeviceToHost));
    double media = h_suma / static_cast<double>(N);

    // 2. Ejecutar Kernel 2 (Varianza) y Kernel 3 (Histograma)
    kernel_varianza<<<numBlocks, BLOCK_SIZE>>>(d_datos, N, media, d_suma_diff_cuad);
    CUDA_CHECK(cudaGetLastError());

    kernel_histograma<<<numBlocks, BLOCK_SIZE>>>(d_datos, N, d_histograma);
    CUDA_CHECK(cudaGetLastError());

    // Copiar resultados finales de vuelta a la CPU (Host)
    int h_min = 0, h_max = 0, h_ceros = 0;
    double h_suma_inv = 0.0, h_suma_log = 0.0, h_suma_diff_cuad = 0.0;
    vector<int> h_histograma(RANGO_MAX);

    CUDA_CHECK(cudaMemcpy(&h_min, d_min, sizeof(int), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(&h_max, d_max, sizeof(int), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(&h_ceros, d_ceros, sizeof(int), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(&h_suma_inv, d_suma_inv, sizeof(double), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(&h_suma_log, d_suma_log, sizeof(double), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(&h_suma_diff_cuad, d_suma_diff_cuad, sizeof(double), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_histograma.data(), d_histograma, RANGO_MAX * sizeof(int), cudaMemcpyDeviceToHost));

    // Calculos escalares finales
    bool contiene_cero = (h_ceros > 0);
    double varianza = h_suma_diff_cuad / static_cast<double>(N);
    double desviacion_estandar = sqrt(varianza);
    double coef_variacion = (desviacion_estandar / media) * 100.0;

    double media_armonica = contiene_cero ? 0.0 : (static_cast<double>(N) / h_suma_inv);
    double media_geometrica = contiene_cero ? 0.0 : exp(h_suma_log / static_cast<double>(N));

    // Mediana desde histograma
    size_t pos1 = (N % 2 == 0) ? (N / 2 - 1) : (N / 2);
    size_t pos2 = N / 2;
    int val1 = -1, val2 = -1;
    size_t acumulado = 0;

    for (int v = 0; v < RANGO_MAX; ++v) {
        acumulado += h_histograma[v];
        if (val1 == -1 && acumulado > pos1) val1 = v;
        if (val2 == -1 && acumulado > pos2) {
            val2 = v;
            break;
        }
    }
    double mediana = (static_cast<double>(val1) + static_cast<double>(val2)) / 2.0;

    // Moda(s) desde histograma
    int max_frecuencia = 0;
    vector<int> modas;
    for (int v = 0; v < RANGO_MAX; ++v) {
        if (h_histograma[v] > max_frecuencia) {
            max_frecuencia = h_histograma[v];
            modas.clear();
            modas.push_back(v);
        } else if (h_histograma[v] == max_frecuencia) {
            modas.push_back(v);
        }
    }

    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));
    // =========================================================================
    // FIN DE MEDICION DE TIEMPO
    // =========================================================================

    float milisegundos = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&milisegundos, start, stop));
    double duracion_segundos = milisegundos / 1000.0;

    // Impresion de resultados (fuera del tiempo medido)
    cout << fixed << setprecision(4);
    cout << "\n================ RESULTADOS (CUDA GPU) ==================" << endl;
    cout << "Cantidad de datos (N):   " << N << endl;
    cout << "Media (Promedio):        " << media << endl;
    cout << "Mediana:                 " << mediana << endl;
    cout << "Moda(s) (frec = " << max_frecuencia << "):      ";
    if (modas.size() > 15) {
        cout << "Existen " << modas.size() << " modas. Primeras 15: ";
        for (size_t i = 0; i < 15; ++i) cout << modas[i] << " ";
    } else {
        for (size_t i = 0; i < modas.size(); ++i) cout << modas[i] << " ";
    }
    cout << endl;
    cout << "Desviacion estandar:     " << desviacion_estandar << endl;
    cout << "Varianza:                " << varianza << endl;
    cout << "Valor maximo:            " << h_max << endl;
    cout << "Valor minimo:            " << h_min << endl;
    cout << "Coeficiente de variacion:" << coef_variacion << " %" << endl;
    if (contiene_cero) {
        cout << "Media armonica:          Indefinida (el arreglo contiene 0)" << endl;
        cout << "Media geometrica:        0.0000 (el arreglo contiene 0)" << endl;
    } else {
        cout << "Media armonica:          " << media_armonica << endl;
        cout << "Media geometrica:        " << media_geometrica << endl;
    }
    cout << "---------------------------------------------------------" << endl;
    cout << setprecision(6);
    cout << "Tiempo de procesamiento: " << duracion_segundos << " segundos" << endl;
    cout << "=========================================================" << endl;

    // Liberar memoria en GPU
    cudaFree(d_datos);
    cudaFree(d_suma);
    cudaFree(d_min);
    cudaFree(d_max);
    cudaFree(d_suma_inv);
    cudaFree(d_suma_log);
    cudaFree(d_ceros);
    cudaFree(d_suma_diff_cuad);
    cudaFree(d_histograma);
    cudaEventDestroy(start);
    return 0;
}
