#include <iostream>
#include <fstream>
#include <vector>
#include <random>
#include <omp.h>
#include <cstdio>

using namespace std;

int main() {
    // Más de 10,000,000 de cantidades numéricas
    const size_t N = 10000050;
    const int MIN_VAL = 0;
    const int MAX_VAL = 1000000;

    cout << "Iniciando generacion paralela de " << N << " numeros..." << endl;
    double inicio = omp_get_wtime();

    vector<int> datos(N);

    // Generación paralela usando OpenMP
    // Cada hilo tiene su propio generador con una semilla determinista basada en su ID
    // para que tus compañeros obtengan EXACTAMENTE los mismos números.
#pragma omp parallel
    {
        int thread_id = omp_get_thread_num();
        mt19937 generador(12345 + thread_id * 1000);
        uniform_int_distribution<int> distribucion(MIN_VAL, MAX_VAL);

#pragma omp for schedule(static)
        for (long long i = 0; i < (long long)N; ++i) {
            datos[i] = distribucion(generador);
        }
    }

    double fin_gen = omp_get_wtime();
    cout << "Numeros generados en memoria en " << (fin_gen - inicio) << " segundos." << endl;
    cout << "Escribiendo archivo datos.txt (esto puede tardar unos segundos)..." << endl;

    // Usamos fopen y buffer grande para escritura ultrarrápida en disco
    FILE* archivo = nullptr;
    fopen_s(&archivo, "../../datos.txt", "w");
    if (!archivo) {
        cerr << "Error al crear el archivo ../datos.txt" << endl;
        return 1;
    }

    // Buffer de 8 MB para acelerar la escritura
    char* buffer = new char[8 * 1024 * 1024];
    setvbuf(archivo, buffer, _IOFBF, 8 * 1024 * 1024);

    for (size_t i = 0; i < N; ++i) {
        fprintf(archivo, "%d\n", datos[i]);
    }

    fclose(archivo);
    delete[] buffer;

    double fin_total = omp_get_wtime();
    cout << "Archivo '../../datos.txt' generado exitosamente en " << (fin_total - inicio) << " segundos totales." << endl;
    cout << "Primeros 5 numeros para verificar igualdad con tu equipo: ";
    for (int i = 0; i < 5; ++i) cout << datos[i] << " ";
    cout << endl;

    return 0;
}