// Radiografía de unas láminas: fotones directos y dispersados que llegan a un detector plano. Es la referencia de
// benchmarks/cross_dispersa.py.
//
//   dispersa salida.txt E_keV historias semilla sid sdd lado_detector celdas lado_cuerpo material:espesor_cm ...
//
// Foco puntual a sid cm del centro del cuerpo, que mide lado_cuerpo x lado_cuerpo y el espesor de sus láminas, y detector
// cuadrado a sdd cm del foco. Los fotones se reparten por igual en el detector. Los materiales, como en laminas.cc.
//
// La salida son dos matrices de celdas x celdas: fotones por historia que llegan sin haber interaccionado y los demás.
#include "G4Box.hh"
#include "G4EmStandardPhysics_option4.hh"
#include "G4Gamma.hh"
#include "G4LogicalVolume.hh"
#include "G4NistManager.hh"
#include "G4PVPlacement.hh"
#include "G4ParticleGun.hh"
#include "G4RunManager.hh"
#include "G4RunManagerFactory.hh"
#include "G4Step.hh"
#include "G4SystemOfUnits.hh"
#include "G4UserSteppingAction.hh"
#include "G4VModularPhysicsList.hh"
#include "G4VUserDetectorConstruction.hh"
#include "G4VUserPrimaryGeneratorAction.hh"
#include "Randomize.hh"
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <string>
#include <vector>

struct Layer { G4Material* material; double thickness; };
static std::vector<Layer> layers;
static std::vector<double> direct, scattered;
static double sid, sdd, side, body, energy;
static int cells;

static G4Material* findMaterial(const std::string& name) {
  auto nist = G4NistManager::Instance();
  if (auto known = nist->FindOrBuildMaterial(name)) return known;
  std::ifstream file(name + ".mat");
  double density;
  int count;
  if (!(file >> density >> count)) throw std::runtime_error("no se encuentra " + name + ".mat");
  auto material = new G4Material(name, density * g / cm3, count, kStateSolid);
  for (int i = 0; i < count; i++) {
    std::string element;
    double fraction;
    file >> element >> fraction;
    material->AddElement(nist->FindOrBuildElement(element), fraction);
  }
  return material;
}

class Setup : public G4VUserDetectorConstruction {
  G4VPhysicalVolume* Construct() override {
    auto world = new G4LogicalVolume(new G4Box("world", 2 * m, 2 * m, 3 * m), findMaterial("G4_Galactic"), "world");
    auto placed = new G4PVPlacement(nullptr, {}, world, "world", nullptr, false, 0);
    double z = 0;
    for (auto& l : layers) z -= 0.5 * l.thickness * cm;
    for (auto& l : layers) {
      double t = l.thickness * cm;
      auto slab = new G4LogicalVolume(new G4Box("slab", body / 2 * cm, body / 2 * cm, t / 2), l.material, "slab");
      new G4PVPlacement(nullptr, {0, 0, z + t / 2}, slab, "slab", world, false, 0);
      z += t;
    }
    return placed;
  }
};

class Source : public G4VUserPrimaryGeneratorAction {
  G4ParticleGun gun{1};
 public:
  Source() {
    gun.SetParticleDefinition(G4Gamma::Definition());
    gun.SetParticleEnergy(energy * keV);
    gun.SetParticlePosition({0, 0, -sid * cm});
  }
  void GeneratePrimaries(G4Event* event) override {
    G4ThreeVector aim((G4UniformRand() - 0.5) * side, (G4UniformRand() - 0.5) * side, sdd);
    gun.SetParticleMomentumDirection(aim.unit());
    gun.GeneratePrimaryVertex(event);
  }
};

class Score : public G4UserSteppingAction {
  void UserSteppingAction(const G4Step* step) override {
    auto track = step->GetTrack();
    if (track->GetDefinition() != G4Gamma::Definition()) {
      track->SetTrackStatus(fStopAndKill);  // aquí los electrones no llegan a ningún sitio
      return;
    }
    auto end = step->GetPostStepPoint();
    if (end->GetStepStatus() != fWorldBoundary) return;
    auto from = step->GetPreStepPoint()->GetPosition(), way = end->GetPosition() - from;
    if (way.z() <= 0) return;
    auto hit = from + way * (((sdd - sid) * cm - from.z()) / way.z());
    int i = std::floor((hit.x() / cm / side + 0.5) * cells), j = std::floor((hit.y() / cm / side + 0.5) * cells);
    if (i < 0 || j < 0 || i >= cells || j >= cells) return;
    // sin interaccionar conserva la dirección con la que salió del foco
    auto line = (from - G4ThreeVector(0, 0, -sid * cm)).cross(way.unit()).mag();
    bool untouched = track->GetParentID() == 0 && line < 1e-6 * mm && end->GetKineticEnergy() > (1 - 1e-9) * energy * keV;
    (untouched ? direct : scattered)[j * cells + i] += 1;
  }
};

int main(int argc, char** argv) {
  std::string output = argv[1];
  energy = std::atof(argv[2]);
  int histories = std::atof(argv[3]);
  sid = std::atof(argv[5]);
  sdd = std::atof(argv[6]);
  side = std::atof(argv[7]);
  cells = std::atoi(argv[8]);
  body = std::atof(argv[9]);
  for (int i = 10; i < argc; i++) {
    std::string text = argv[i];
    size_t a = text.find(':');
    layers.push_back({findMaterial(text.substr(0, a)), std::stod(text.substr(a + 1))});
  }
  direct.assign(cells * cells, 0.0);
  scattered.assign(cells * cells, 0.0);

  auto run = G4RunManagerFactory::CreateRunManager(G4RunManagerType::SerialOnly);
  G4Random::setTheSeed(std::atol(argv[4]));
  run->SetUserInitialization(new Setup);
  auto physics = new G4VModularPhysicsList;
  physics->RegisterPhysics(new G4EmStandardPhysics_option4);
  physics->SetVerboseLevel(0);
  run->SetUserInitialization(physics);
  run->SetUserAction(new Source);
  run->SetUserAction(new Score);
  run->Initialize();
  run->BeamOn(histories);

  std::ofstream out(output);
  for (auto* image : {&direct, &scattered}) {
    for (double n : *image) out << n / histories << " ";
    out << "\n";
  }
  delete run;
}
