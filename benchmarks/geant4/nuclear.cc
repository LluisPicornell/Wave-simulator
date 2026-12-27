// Primera interacción nuclear de un protón en un elemento puro. De aquí sale wavesim/particles/datos/protones.npz.
//
//   nuclear elemento E_MeV protones semilla salida.bin > salida.log
//
// La salida son ternas de float32. Cada suceso empieza con (-1, 0 elástico o 1 inelástico, energía local en MeV) y
// sigue con (código, energía en MeV, cos θ) de cada partícula: 1 protón, 2 neutrón, 3 fotón, 4 deuterón, 5 tritón,
// 6 He-3, 7 alfa, 8 fragmento mayor, 9 lo demás. La última línea del .log cuenta los sucesos y el camino recorrido.
#include "G4Box.hh"
#include "G4LogicalVolume.hh"
#include "G4NistManager.hh"
#include "G4PVPlacement.hh"
#include "G4ParticleGun.hh"
#include "G4PhysListFactory.hh"
#include "G4Proton.hh"
#include "G4RunManager.hh"
#include "G4RunManagerFactory.hh"
#include "G4Step.hh"
#include "G4SystemOfUnits.hh"
#include "G4UImanager.hh"
#include "G4UserSteppingAction.hh"
#include "G4VModularPhysicsList.hh"
#include "G4VProcess.hh"
#include "G4VUserDetectorConstruction.hh"
#include "G4VUserPrimaryGeneratorAction.hh"
#include "Randomize.hh"
#include <cstdio>
#include <cstdlib>
#include <map>
#include <string>

static std::string element;
static FILE* output;
static double path = 0;
static long elastic = 0, inelastic = 0;

class Detector : public G4VUserDetectorConstruction {
  G4VPhysicalVolume* Construct() override {
    auto material = new G4Material("target", 1 * g / cm3, 1, kStateSolid);
    if (element == "O16") {  // sólo este isótopo: la cascada binaria trata aparte los demás
      auto oxygen = new G4Element("O16", "O", 1);
      oxygen->AddIsotope(new G4Isotope("O16", 8, 16, 15.995 * g / mole), 1.0);
      material->AddElement(oxygen, 1.0);
    } else {
      material->AddElement(G4NistManager::Instance()->FindOrBuildElement(element), 1.0);
    }
    auto world = new G4LogicalVolume(new G4Box("world", 1 * km, 1 * km, 1 * km), material, "world");
    return new G4PVPlacement(nullptr, {}, world, "world", nullptr, false, 0);
  }
};

class Source : public G4VUserPrimaryGeneratorAction {
  G4ParticleGun gun{1};
 public:
  explicit Source(double energy) {
    gun.SetParticleDefinition(G4Proton::Definition());
    gun.SetParticleEnergy(energy * MeV);
    gun.SetParticleMomentumDirection({0, 0, 1});
  }
  void GeneratePrimaries(G4Event* event) override { gun.GeneratePrimaryVertex(event); }
};

static void write(float a, float b, float c) {
  float row[3] = {a, b, c};
  std::fwrite(row, sizeof(float), 3, output);
}

static int code(const G4ParticleDefinition* particle) {
  static const std::map<std::string, int> codes{{"proton", 1}, {"neutron", 2}, {"gamma", 3}, {"deuteron", 4},
                                                {"triton", 5}, {"He3", 6},     {"alpha", 7}};
  auto known = codes.find(particle->GetParticleName());
  return known != codes.end() ? known->second : particle->GetBaryonNumber() > 4 ? 8 : 9;
}

class Score : public G4UserSteppingAction {
  void UserSteppingAction(const G4Step* step) override {
    auto track = step->GetTrack();
    if (track->GetTrackID() != 1) {
      track->SetTrackStatus(fStopAndKill);
      return;
    }
    path += step->GetStepLength() / cm;
    auto end = step->GetPostStepPoint();
    auto process = end->GetProcessDefinedStep()->GetProcessName();
    if (process != "hadElastic" && process != "protonInelastic") return;
    bool broken = process == "protonInelastic";
    (broken ? inelastic : elastic)++;
    write(-1, broken, step->GetTotalEnergyDeposit() / MeV);
    if (track->GetTrackStatus() == fAlive) write(1, end->GetKineticEnergy() / MeV, end->GetMomentumDirection().z());
    for (auto child : *step->GetSecondaryInCurrentStep())
      write(code(child->GetDefinition()), child->GetKineticEnergy() / MeV, child->GetMomentumDirection().z());
    track->SetTrackStatus(fKillTrackAndSecondaries);
  }
};

int main(int, char** argv) {
  element = argv[1];
  G4Random::setTheSeed(std::atol(argv[4]));
  output = std::fopen(argv[5], "wb");
  auto run = G4RunManagerFactory::CreateRunManager(G4RunManagerType::SerialOnly);
  run->SetUserInitialization(new Detector);
  G4PhysListFactory factory;
  auto physics = factory.GetReferencePhysList("QGSP_BIC");
  physics->SetVerboseLevel(0);
  run->SetUserInitialization(physics);
  run->SetUserAction(new Source(std::atof(argv[2])));
  run->SetUserAction(new Score);
  run->Initialize();
  // sin pérdidas de energía, el protón llega a la reacción con la que salió
  for (std::string name : {"hIoni", "msc", "CoulombScat", "hBrems", "hPairProd"})
    G4UImanager::GetUIpointer()->ApplyCommand("/process/inactivate " + name + " proton");
  run->BeamOn(std::atof(argv[3]));
  std::fclose(output);
  std::printf("RES %s %s el %ld in %ld path %g\n", argv[1], argv[2], elastic, inelastic, path);
  delete run;
}
