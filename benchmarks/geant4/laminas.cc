// Haz de lápiz sobre láminas: energía que queda en cada celda (z, x). Es la referencia de
// benchmarks/cross_particulas.py.
//
//   laminas salida.txt partícula E_MeV historias semilla nx dx_cm material:espesor_cm:láminas ...
//
// Un material es un nombre del NIST (G4_WATER) o un archivo <nombre>.mat: densidad (g/cm³), número de elementos, pares
// "elemento fracción" y, si se quiere, I (eV). La variable FISICA elige el modelo de los electrones: opt4 (por
// defecto) o ss, que sigue una a una las colisiones con los núcleos. Los protones usan QGSP_BIC_EMZ.
//
// La salida son cuatro líneas: historias, láminas, columnas y dx; bordes de las láminas; MeV por historia de cada celda
// (la última columna reúne lo que cae fuera de las nx); y lo que se escapa como fotones, neutrones, protones y lo
// demás.
#include "G4Box.hh"
#include "G4EmStandardPhysicsSS.hh"
#include "G4EmStandardPhysics_option4.hh"
#include "G4LogicalVolume.hh"
#include "G4NistManager.hh"
#include "G4PVPlacement.hh"
#include "G4ParticleGun.hh"
#include "G4ParticleTable.hh"
#include "G4PhysListFactory.hh"
#include "G4RunManager.hh"
#include "G4RunManagerFactory.hh"
#include "G4Step.hh"
#include "G4StepLimiterPhysics.hh"
#include "G4SystemOfUnits.hh"
#include "G4UserLimits.hh"
#include "G4UserSteppingAction.hh"
#include "G4VModularPhysicsList.hh"
#include "G4VUserDetectorConstruction.hh"
#include "G4VUserPrimaryGeneratorAction.hh"
#include "Randomize.hh"
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <string>
#include <vector>

struct Layer { G4Material* material; double thickness; int slices; };
static std::vector<Layer> layers;
static std::vector<double> edges{0.0}, deposited;
static double escaped[4] = {0, 0, 0, 0}, dx;
static int nx;

static G4Material* findMaterial(const std::string& name) {
  auto nist = G4NistManager::Instance();
  if (auto known = nist->FindOrBuildMaterial(name)) return known;
  std::ifstream file(name + ".mat");
  double density, excitation;
  int count;
  if (!(file >> density >> count)) throw std::runtime_error("no se encuentra " + name + ".mat");
  auto material = new G4Material(name, density * g / cm3, count, kStateSolid);
  for (int i = 0; i < count; i++) {
    std::string element;
    double fraction;
    file >> element >> fraction;
    material->AddElement(nist->FindOrBuildElement(element), fraction);
  }
  if (file >> excitation) material->GetIonisation()->SetMeanExcitationEnergy(excitation * eV);
  return material;
}

class Detector : public G4VUserDetectorConstruction {
  G4VPhysicalVolume* Construct() override {
    auto world = new G4LogicalVolume(new G4Box("world", 2 * m, 2 * m, 3 * m), findMaterial("G4_Galactic"), "world");
    auto placed = new G4PVPlacement(nullptr, {}, world, "world", nullptr, false, 0);
    double z = 0;
    for (auto& l : layers) {
      double t = l.thickness * cm;
      auto slab = new G4LogicalVolume(new G4Box("slab", 1 * m, 1 * m, t / 2), l.material, "slab");
      // con el paso libre, los electrones que nacen dentro se abren de menos: un haz de fotones de 6 MeV deja un 4 % más
      // en el eje que con pasos de 0.25 mm
      slab->SetUserLimits(new G4UserLimits(std::min(0.5 * t / l.slices, 0.25 * mm)));
      new G4PVPlacement(nullptr, {0, 0, z + t / 2}, slab, "slab", world, false, 0);
      z += t;
    }
    return placed;
  }
};

class Source : public G4VUserPrimaryGeneratorAction {
  G4ParticleGun gun{1};
 public:
  Source(const std::string& particle, double energy) {
    gun.SetParticleDefinition(G4ParticleTable::GetParticleTable()->FindParticle(particle));
    gun.SetParticleEnergy(energy * MeV);
    gun.SetParticlePosition({0, 0, -1 * mm});
    gun.SetParticleMomentumDirection({0, 0, 1});
  }
  void GeneratePrimaries(G4Event* event) override { gun.GeneratePrimaryVertex(event); }
};

class Score : public G4UserSteppingAction {
  void UserSteppingAction(const G4Step* step) override {
    auto end = step->GetPostStepPoint();
    if (end->GetStepStatus() == fWorldBoundary) {
      auto name = step->GetTrack()->GetDefinition()->GetParticleName();
      escaped[name == "gamma" ? 0 : name == "neutron" ? 1 : name == "proton" ? 2 : 3] += end->GetKineticEnergy() / MeV;
    }
    double energy = step->GetTotalEnergyDeposit() / MeV;
    if (energy <= 0) return;
    // un punto al azar del paso reparte la energía entre las celdas que cruza
    auto start = step->GetPreStepPoint()->GetPosition();
    auto where = start + G4UniformRand() * (end->GetPosition() - start);
    double z = where.z() / cm;
    if (z < 0 || z >= edges.back()) return;
    int i = std::upper_bound(edges.begin(), edges.end(), z) - edges.begin() - 1;
    int j = std::floor(where.x() / cm / dx + 0.5 * nx);
    deposited[i * (nx + 1) + (j < 0 || j >= nx ? nx : j)] += energy;
  }
};

int main(int argc, char** argv) {
  std::string output = argv[1], particle = argv[2];
  double energy = std::atof(argv[3]);
  int histories = std::atof(argv[4]);
  nx = std::atoi(argv[6]);
  dx = std::atof(argv[7]);
  for (int i = 8; i < argc; i++) {
    std::string text = argv[i];
    size_t a = text.find(':'), b = text.rfind(':');
    Layer l{findMaterial(text.substr(0, a)), std::stod(text.substr(a + 1, b - a - 1)), std::stoi(text.substr(b + 1))};
    double top = edges.back();
    for (int k = 1; k <= l.slices; k++) edges.push_back(top + l.thickness * k / l.slices);
    layers.push_back(l);
  }
  deposited.assign((edges.size() - 1) * (nx + 1), 0.0);

  auto run = G4RunManagerFactory::CreateRunManager(G4RunManagerType::SerialOnly);
  G4Random::setTheSeed(std::atol(argv[5]));
  run->SetUserInitialization(new Detector);
  const char* model = std::getenv("FISICA");
  G4VModularPhysicsList* physics;
  if (particle == "proton") {
    G4PhysListFactory factory;
    physics = factory.GetReferencePhysList("QGSP_BIC_EMZ");
  } else {
    physics = new G4VModularPhysicsList;
    if (model && std::string(model) == "ss") physics->RegisterPhysics(new G4EmStandardPhysicsSS);
    else physics->RegisterPhysics(new G4EmStandardPhysics_option4);
  }
  physics->SetVerboseLevel(0);
  physics->RegisterPhysics(new G4StepLimiterPhysics);
  physics->SetDefaultCutValue(0.1 * mm);
  run->SetUserInitialization(physics);
  run->SetUserAction(new Source(particle, energy));
  run->SetUserAction(new Score);
  run->Initialize();
  run->BeamOn(histories);

  std::ofstream out(output);
  out << histories << " " << edges.size() - 1 << " " << nx + 1 << " " << dx << "\n";
  for (double z : edges) out << z << " ";
  out << "\n";
  for (double e : deposited) out << e / histories << " ";
  out << "\n";
  for (double e : escaped) out << e / histories << " ";
  out << "\n";
  delete run;
}
