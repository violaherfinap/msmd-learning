@description('Nama Azure Container Apps environment.')
param environmentName string = 'msmd-env'

@description('Nama container app demo MSMD.')
param appName string = 'msmd-demo'

@description('Container image, misalnya ghcr.io/<owner>/msmd-demo:latest.')
param image string

@description('CPU per replica (Consumption: 0.25-4.0, memory harus 2x CPU dalam GiB).')
param cpu string = '1.0'

@description('Memory per replica, misalnya 2.0Gi.')
param memory string = '2.0Gi'

@minValue(0)
param minReplicas int = 0

@minValue(1)
param maxReplicas int = 1

@description('Thread OpenMP untuk inference CPU.')
param ompNumThreads string = '1'

@description('Short git commit yang ditampilkan di /api/health.')
param buildCommit string = 'unknown'

@description('Tanggal commit (YYYY-MM-DD) yang ditampilkan di /api/health.')
param buildDate string = ''

@description('Registry server bila image private (misalnya myregistry.azurecr.io). Kosongkan untuk image public.')
param registryServer string = ''

@description('Username registry untuk image private.')
param registryUsername string = ''

@secure()
@description('Password/token registry untuk image private.')
param registryPassword string = ''

var hasRegistry = !empty(registryServer)

resource environment 'Microsoft.App/managedEnvironments@2024-03-01' = {
  name: environmentName
  location: resourceGroup().location
  properties: {
    workloadProfiles: [
      {
        name: 'Consumption'
        workloadProfileType: 'Consumption'
      }
    ]
  }
}

resource app 'Microsoft.App/containerApps@2024-03-01' = {
  name: appName
  location: resourceGroup().location
  properties: {
    managedEnvironmentId: environment.id
    configuration: {
      activeRevisionsMode: 'Single'
      ingress: {
        external: true
        targetPort: 8000
        transport: 'auto'
        allowInsecure: false
        traffic: [
          {
            latestRevision: true
            weight: 100
          }
        ]
      }
      secrets: hasRegistry
        ? [
            {
              name: 'registry-password'
              value: registryPassword
            }
          ]
        : []
      registries: hasRegistry
        ? [
            {
              server: registryServer
              username: registryUsername
              passwordSecretRef: 'registry-password'
            }
          ]
        : []
    }
    template: {
      containers: [
        {
          name: 'msmd-demo'
          image: image
          resources: {
            cpu: json(cpu)
            memory: memory
          }
          env: [
            {
              name: 'OMP_NUM_THREADS'
              value: ompNumThreads
            }
            {
              name: 'MSMD_BUILD_COMMIT'
              value: buildCommit
            }
            {
              name: 'MSMD_BUILD_DATE'
              value: buildDate
            }
          ]
          probes: [
            {
              type: 'Startup'
              httpGet: {
                path: '/api/health'
                port: 8000
                scheme: 'HTTP'
              }
              initialDelaySeconds: 5
              periodSeconds: 10
              timeoutSeconds: 5
              failureThreshold: 10
              successThreshold: 1
            }
            {
              type: 'Readiness'
              httpGet: {
                path: '/api/health'
                port: 8000
                scheme: 'HTTP'
              }
              periodSeconds: 10
              timeoutSeconds: 5
              failureThreshold: 3
              successThreshold: 1
            }
            {
              type: 'Liveness'
              httpGet: {
                path: '/api/health'
                port: 8000
                scheme: 'HTTP'
              }
              periodSeconds: 30
              timeoutSeconds: 5
              failureThreshold: 3
              successThreshold: 1
            }
          ]
        }
      ]
      scale: {
        minReplicas: minReplicas
        maxReplicas: maxReplicas
      }
    }
  }
}

output fqdn string = app.properties.configuration.ingress.fqdn
output url string = 'https://${app.properties.configuration.ingress.fqdn}'
