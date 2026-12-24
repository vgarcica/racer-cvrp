// Arranque de FILO2 desde una solución dada (fichero .sol de CVRPLIB). GPL-3.0, como FILO2.
#pragma once
#include <fstream>
#include <sstream>
#include <string>
#include "Solution.hpp"
namespace cobra {
    inline bool leer_inicial(const Instance &instance, Solution &solution, const std::string &path) {
        std::ifstream f(path);
        if (!f) return false;
        solution.reset();
        for (auto i = instance.get_customers_begin(); i < instance.get_customers_end(); i++)
            solution.build_one_customer_route</*record_action=*/false>(i);
        std::string linea;
        while (std::getline(f, linea)) {
            const auto p = linea.find(':');
            if (linea.rfind("Route", 0) != 0 || p == std::string::npos) continue;
            std::istringstream ss(linea.substr(p + 1));
            int v, primero = -1;
            while (ss >> v) {
                if (primero < 0) primero = v;
                else solution.append_route(solution.get_route_index(primero), solution.get_route_index(v));
            }
        }
        return true;
    }
}
